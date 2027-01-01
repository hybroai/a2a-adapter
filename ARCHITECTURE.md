# A2A Adapter SDK — Architecture (v0.2)

## Overview

The A2A Adapter SDK converts any AI agent into an A2A Protocol server. The key insight: adapters should only answer "given text, return text" — everything else is delegated to the official A2A SDK. A thin CLI constructs selected CLI-backed adapters and then enters the same server layer as Python callers.

## Design Principles

1. **SDK-First** — use A2A SDK's `DefaultRequestHandler`, `TaskStore`, `TaskUpdater` for all protocol handling
2. **Minimal Surface** — single required method: `invoke(user_input) -> str`
3. **Layered Escape Hatch** — Level 1: `invoke()` / Level 2: `stream()` / Level 3: implement `AgentExecutor` directly
4. **Open-Closed** — extend via `register_adapter()` without modifying core
5. **Single Import Source** — `from a2a_adapter import XxxAdapter, serve_agent`
6. **Thin CLI** — parse process/server options, construct an existing adapter,
   and delegate to `serve_agent()` without duplicating protocol behavior

## Architecture Layers

```
┌──────────────────────────────────────────────────────────────┐
│  Layer 1: User-Facing Interface                              │
│  CLI → existing adapter → serve_agent()                      │
│  Python → serve_agent() / to_a2a() / build_agent_card()      │
│  (a2a_adapter/cli.py, a2a_adapter/server.py)                 │
├──────────────────────────────────────────────────────────────┤
│  Layer 2: A2A SDK Protocol Handling                          │
│  DefaultRequestHandler + InMemoryTaskStore                   │
│  (a2a-sdk — handles JSON-RPC, SSE, task lifecycle)           │
├──────────────────────────────────────────────────────────────┤
│  Layer 3: Bridge                                             │
│  AdapterAgentExecutor (implements AgentExecutor ABC)          │
│  (a2a_adapter/executor.py)                                   │
├──────────────────────────────────────────────────────────────┤
│  Layer 4: Adapter Interface                                  │
│  BaseA2AAdapter (invoke / stream / cancel / close)           │
│  (a2a_adapter/base_adapter.py)                               │
├──────────────────────────────────────────────────────────────┤
│  Layer 5: Framework Drivers                                  │
│  N8nAdapter / LangChainAdapter / LangGraphAdapter / ...      │
│  (a2a_adapter/integrations/*.py)                             │
└──────────────────────────────────────────────────────────────┘
```

## Request Flow

### message/send (non-streaming)

```
A2A Client → HTTP POST /
  → A2AStarletteApplication (routes JSON-RPC)
    → _RequestHandler.on_message_send()
      → refuse an inline push config while push is off, files the adapter can't
        read, and a message to a running task
    → DefaultRequestHandler.on_message_send()
      → creates RequestContext + EventQueue
      → asyncio.create_task(executor.execute(ctx, queue))
        → AdapterAgentExecutor.execute()
          → TaskUpdater.start_work()
          → adapter.invoke(user_input, context_id)
          → drop non-text parts outside acceptedOutputModes (fail if none is left)
          → an agent's messages before its last one (AgentMessages):
            TaskUpdater.start_work(message), kept in the task's history
          → TaskUpdater.add_artifact(text)
          → TaskUpdater.complete()
      → ResultAggregator collects events → returns Task
```

### message/stream (SSE streaming)

```
A2A Client → HTTP POST /
  → DefaultRequestHandler.on_message_send_stream()
    → same flow, but events are SSE-streamed
      → adapter.stream(user_input, context_id)
        → each yielded chunk outside acceptedOutputModes → skipped, never sent
        → each yielded chunk → TaskUpdater.add_artifact(), at once
        → the agent begins its next message (AgentMessages) → the text so far
          is sent with TaskUpdater.start_work(message), and the new text
          replaces it in the same artifact (append=False)
      → one empty text piece with last_chunk=True closes the artifact
      → TaskUpdater.complete()
```

### tasks/cancel

```
A2A Client → HTTP POST / (tasks/cancel)
  → DefaultRequestHandler.on_cancel_task()
    → AdapterAgentExecutor.cancel()    (execute() is still running)
      → adapter.cancel()          (may await; CLI adapters kill the CLI's
                                   process group on POSIX)
        an execute() that ends meanwhile waits for this cancel before it
        returns, so the event queue stays open for the terminal state;
        until then it sends no terminal state or late artifact of its own
        (an open streaming artifact is left open)
      → TaskUpdater.cancel()
        if adapter.cancel() raised: interrupt execute() and wait
        (≤ _CANCEL_SETTLE_TIMEOUT, 10 s) for the run to unwind; canceled
        if it stopped, else one failed state ("Cancel failed …"), which
        the RPC returns as the task, not an error. The SDK's per-task lock
        is held until here, so a resubscribe or second cancel of that task
        waits too
    → interrupts execute() if it is still running (CancelledError)
```

## Core Components

### BaseA2AAdapter (`base_adapter.py`)

The only interface framework developers implement:

```python
class BaseA2AAdapter(ABC):
    @abstractmethod
    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs) -> str: ...

    async def stream(self, user_input: str, context_id: str | None = None, **kwargs) -> AsyncIterator[str]: ...
    async def cancel(self, **kwargs) -> None: ...
    async def close(self) -> None: ...
    def get_metadata(self) -> AdapterMetadata: ...
```

CLI adapters built on the subprocess runtime (`_run_subprocess` /
`_run_subprocess_streaming`) start the CLI in its own session on POSIX, so
cancel, timeout, `close()` and shutdown kill the CLI's whole process group
(shells, MCP servers, tool processes), not only the direct child, also when the
CLI itself has already exited and left children in the group. A process
that moves itself into a new session escapes the group, unless the adapter
sets `_kill_detached_descendants` (Claude Code, Codex, Antigravity, OpenClaw and
headless DeepSeek Harness do, since those CLIs start tool commands outside their
own group): on a kill it then stops the CLI's group, finds its descendants with
`ps`, and kills those outside the group first. A process whose parent has already
exited is not found. Windows still kills only the direct child.

An adapter whose CLI works in another process sets `_stop_grace`, in seconds.
`OpenClawAdapter` does, because OpenClaw's Gateway runs the turn, and goes on
with it when the CLI is killed. The runtime then sends the CLI itself one SIGTERM
(not its group: a launcher passes the signal on, and a second one would end the
CLI early), waits up to that long for it to exit, and kills the process group
after that. With `_kill_detached_descendants`, its descendants outside the group
are listed before the SIGTERM, and those that still run are killed too. This
covers cancel, timeout, `close()` and Ctrl+C; `tasks/cancel` returns once the CLI
has exited and its output is closed. A CLI that was asked to stop is not run again as one with a stale
session. The timeout or interruption of a streaming run does not use the grace.
A run whose CLI is just starting at `close()` or Ctrl+C is stopped as well,
streaming or not, in every adapter built on this runtime. New turns that run under
`_owned_stream` (file input or output) are refused after either.

Neither reaches every waiting turn: Ctrl+C stops only CLIs, `close()` also the turns
under `_owned_stream`, and each stopped turn frees a lock for the next one. So the CLI
adapters check `_check_open()` after each wait (`_hold()` takes the conversation lock
or the file-check lock and checks) and before they save files or make the output folder;
the runtime checks right before it starts a CLI, also for a stale-session retry. A turn
that waited then fails with "`<Adapter>` is closed". `_closing` counts the stops: a text
turn compares it with the count at its arrival, and hands that on to the runtime and its
retry, so a text message sent after `close()` still runs (OpenClaw, Pi and omp refuse
it). A custom adapter that waits before its run can use the same two methods.

`PiAdapter` and `OmpAdapter`, which
run their own long-lived process, spawn it the same way. Pi gets SIGTERM first
(a cancel sends no `abort`), on which it closes its MCP servers and kills each
command's own process group. A process that a command moved into another group
survives that, so Pi's descendants are listed before the SIGTERM, and those that
still run after it (same PID, group and start time) are killed with their
descendants. The search covers
the SIGKILL, on Ctrl+C or when Pi does not exit in time. The next turn starts Pi
again on the same session. omp is always killed with SIGKILL while it is alive,
since the search finds nothing once omp has exited.
A cancel or timeout of a turn whose prompt was sent kills it too, after the
turn's `abort` has settled (no `abort` if omp had already ended the turn),
because an `abort` leaves omp's background jobs running. Without the `abort` the
next turn can run the ended turn's command again. The next turn starts omp again
on its newest session.
Both adapters know a process from before its start until its close has returned,
and start the next one only then: also when repeated cancels ended the turn
earlier, two processes never write one session.
A stopped request stays unanswered in the session, and Pi and omp answer it again
after the restart. So after a cancel, timeout or crash both adapters put a fixed
note (`_STOPPED_NOTE`) before the next message of that conversation. Slash
commands go out unchanged; the note then waits for the next other message, and stays until a turn that
carried it has finished. It is kept in memory only: a server restart forgets it.
A turn can also fail while the agent goes on running: its model could not be
reached, or it gave no text. That request is unanswered too, so the next message
gets `_FAILED_NOTE` (if omp takes it out, see below, `_REMOVED_NOTE`), by the same
rules; the process is not closed for it. The same
holds when omp answered but its last background run failed, since the end of the
session then waits for an answer. While the agent goes on running, a prompt for
which it sent no `agent_start` (never sent, refused, or stopped by omp for a
missing key or its cost cap) is not in the session and leaves no note.
The note alone does not always stop the model. So when omp opens a saved session
that ends in requests without an answer (no finished message with text, no command
result; omp normally hides aborted and failed messages from the model),
`remove_unanswered_requests` moves the end of the conversation to before them with
omp's `navigate_tree`, and the next message gets only `_REMOVED_NOTE`. That reads
only the session, so it also works after a server restart. If omp cannot do it, the
request stays, with the note it had. Pi's RPC has no such command.
The same is done right after a turn failed while omp goes on running, before the
turn gives up the conversation's gate, so the next message waits for it. There a
failed message that has text counts as an answer: that request stays, with
`_FAILED_NOTE`. omp has ended its own retries by then. If a cancel, a close or
`_REMOVAL_TIMEOUT` (5 seconds) cuts the removal short, omp may still be moving the
session, so it is closed, and the next start takes the request out. omp does not
write the new end of the conversation to its file at once. If the adapter kills omp
before the next entry, the file still ends in the request, and the next start takes
it out again. If omp ends by itself (its server was killed with SIGKILL), it has
saved the shorter conversation: a new server then finds nothing to take out, and the
next message gets no note.

Pi and omp run one process and one session per A2A conversation
(`integrations/_rpc_pool.py`). `RpcPoolAdapter`, the base of both adapters, maps
a context to a conversation object (`_PiConversation`, `_OmpConversation`), which
owns the process, the turn gate and the unanswered-request note:

- The session name is a digest of the `contextId` (`digest_name`): Pi's
  `--session-id`, or a folder in omp's `session_dir`. So no list is stored, and a
  context finds its session after a restart. A message without a context gets a
  random name. `enforce_single_context=False` gives all contexts one name, and
  Pi's `session_id` fixes the name and refuses a second context.
- A turn takes the conversation's gate, then one of `_MAX_RUNNING` (8) places,
  then the startup lock. A queued turn of the same conversation takes no place.
- A process whose turn has ended is idle: it is closed after `_IDLE_SECONDS`
  (600), or earlier when `_MAX_IDLE` (4) others became idle after it. The close
  holds the startup lock, so a message that arrives meanwhile waits for it and
  then starts a new process.
- `kill_children_now()` also marks the adapter as closed. The server drains
  after Ctrl+C, and a freed place would otherwise start a waiting message. A turn
  checks this when it gets its place, before it reads its files, and again before it
  saves them.
- Conversation objects stay after their process is closed; over `_MAX_SESSIONS`
  the least recently used ones without a turn or process are dropped. That loses
  their note, never their session.

Pi repeats a failed model request by itself. So an assistant message that ended
with an error (`stopReason` in `message_end`) fails the task, also when text was
already sent, unless Pi says something after it and that message ends well.
Pi's `errorMessage` is part of the error, which only the server log shows by
default; image mode and file output drop it. Pi keeps running, and the adapter does not send
the prompt again.

A cancel that finds no running CLI queues a per-task marker; the executor
calls `_release_task(task_id)` once the task's `execute()` and `cancel()`
have both finished, so unconsumed markers do not pile up. Adapters that keep
their own per-task cancel markers (Pi, omp, DeepSeek Harness) override it.
`timeout` bounds the whole run for both invoke and stream (a streaming CLI
that keeps printing still stops at the deadline; omp then gets up to 2 more
seconds to settle its `abort`, and up to `_REMOVAL_TIMEOUT` to take out a request
that failed). The stale-session retry
gets a fresh budget for ordinary text turns. Image and file turns instead
share one deadline across validation, acquisition/startup, model checks,
execution and any permitted retry.
`_parse_invoke_output` returns a `ParseResult`. When its optional `parts`
tuple is set, `_run_subprocess` returns those parts as `list[Part]` and
ignores `text`. The executor then writes them to the response artifact in
order. `OpenClawAdapter` with `media_output=True` uses this for media URLs.
An adapter whose agent sends several messages returns `AgentMessages(..., files=...)`
instead: the earlier messages stay progress, and the files follow the last one
in the same artifact.

### Claude Code inline images and PDFs

`ClaudeCodeAdapter` reads the original `context.message.parts` only when
attachments are present. `image_input` turns on images, `file_input` PDFs and
[text files](#claude-code-text-files). The optional `images` extra supplies Pillow for images; the
shared policy checks MIME, count, bytes, dimensions and static image data
before the first CLI call. The same MIME set drives the default Agent Card.
A prebuilt card or skill may advertise fewer image types, not more; narrowing
the advertisement does not change the adapter's own checks.

For PDFs, `extract_image_input(..., file_types=...)` checks the type, the size, and
the header and trailer; pages, passwords and content are left to Claude. Images
and PDFs share one count and one total size. A PDF goes out as a base64
`document` block, which the
[Agent SDK reference](https://code.claude.com/docs/en/agent-sdk/typescript#sdkusermessage)
allows in a user message. Claude Code 2.1.358 read one, also in a resumed
session (live check). Before 2.1.284, a malformed document block made every
later turn of the session fail.

Both `invoke` and `stream` use one streaming subprocess path for attachments.
It sends one ordered user message on stdin with `--input-format stream-json`,
then EOF. No prompt argument is created, and no file for an image or a PDF. The wire reference is
the [Python Agent SDK bundling Claude Code 2.1.347](https://github.com/anthropics/claude-agent-sdk-python/blob/33f3d43a285ee8ac8b1605a9074fb6d7a2970a03/src/claude_agent_sdk/_cli_version.py)
and its [user-message transport](https://github.com/anthropics/claude-agent-sdk-python/blob/33f3d43a285ee8ac8b1605a9074fb6d7a2970a03/src/claude_agent_sdk/client.py#L307-L326).
The offline fixture checks that contract, not a live CLI or model.

An owned producer runs preparation and IO independently of the consumer
and waits for demand after each chunk. Cancel, timeout and close can stop it
even while a caller holds a yielded chunk. A retry rebuilds the command
with the same stdin only for an explicit missing resumed session before
any work; a silent failure does not qualify. Claude's raw failure details
are withheld for these turns because stderr or an error event can echo
the attachment. Request diagnostics must also protect raw parts before
the executor sees them, including on requests rejected by the SDK.

When the API refuses a file, Claude Code (2.1.358, live check) removes it from
the session, goes on without it and ends with `is_error: false`. The only sign
is an `assistant` event with `error: "invalid_request"`. In a turn with
images or PDFs the adapter then sends nothing more, lets Claude end, and fails the
task. Claude must not be stopped at the event: it saves the removal later, so
the file would stay in the session and be refused again with the next file
(seen live). A cancel or timeout after the event has that effect; the next turn
that runs to its end clears it. A subagent's event does not count, nor does one
in a turn without images and PDFs, where the file is from an earlier message.

### Claude Code text files

Text files use `staged_files` (see [Antigravity text files](#antigravity-text-files)),
not the API's `document` block with a plain text source. A block would put the
whole file into the conversation and keep it there, so one long log could fill the
context for every later message. From a file Claude can read pages or search.
That a text source works in Claude Code's stream input was not checked.

The files are written under the context lock and the turn's one deadline, after
the whole message is checked. Their absolute paths follow the last text block;
the frame is then the same for a stale-session retry. They are removed after
Claude is reaped and before the lock is released. At the deadline the wait for the
exit can be cut short, since the base runtime and `_owned_stream` both time the
turn: Claude has been sent SIGKILL by then. Claude Code allows reads in the
working directory without approval, so options that run it elsewhere
(`--worktree`, `--remote`, `--teleport`) are refused at startup, unless only PDFs
are on. Claude Code 2.1.358 read the files without approval, also in a resumed
session and with a symlinked working directory (live check).

### Claude Code file output

With `file_output=True`, both `invoke()` and `stream()` use the owned
streaming turn, including for plain text. Each direct call has its own task
ID even when it shares a conversation lock. `_file_output.outbox` uses the
[same storage and limits as Codex](#codex-file-output). Its instruction
follows the text on stdin, or is the last text block of an attachment frame.
Only an explicit missing session before any work permits a retry. It clears
the outbox and keeps the same prompt and deadline.

Text is delivered while Claude runs. Blank assistant messages do not create
message boundaries. Missing executable errors keep their startup diagnostic;
CLI failures after startup omit details that could quote stdin. Only a
successful `result` and zero exit permit collection, never a refused input
or a truncated stream.
A stream may end without text in this mode: the adapter checks for files
or a skipped-file notice before declaring an empty reply. The owner finishes
cleanup and releases the lock before `stream()` yields the notice and `raw`
parts. The executor appends them to the final artifact; `invoke()` instead
returns `AgentMessages` with `.files`.

### Codex inline images

The [Codex 0.162.1 CLI](https://github.com/openai/codex/blob/rust-v0.162.1/codex-rs/exec/src/cli.rs)
and [exec implementation](https://github.com/openai/codex/blob/rust-v0.162.1/codex-rs/exec/src/lib.rs#L929-L1005)
take local images before a text prompt. The non-streaming adapter builds
`exec [resume ID] --json --image PATH ... -` and sends the current message's
nonblank joined text on stdin. Image-only turns fail before file creation.
No client filename is used, and neither stderr nor the generated command
line is included in adapter diagnostics.

Inside the context lock, a bounded worker validates the whole message
before writing original bytes to numbered files (POSIX 0600) under a
fresh directory (0700). Other contexts can run while the CLI uses the
files. A missing-thread error must identify the resumed thread and be
the only diagnostic, without any work event, to permit one fresh attempt.
The command is rebuilt with the same paths. The turn owner waits for
in-flight writes and late spawns, reaps a cancelled process group, and
removes the directory before returning. The cleanup boundary is the
adapter's temporary directory, not Codex's session store or crash recovery.

### Codex text files

With `file_input=True`, `CodexAdapter` accepts text files next to a prompt,
alone or with images. `_file_turn` serves both kinds: `_staged` checks the
whole message, saves the images as above and the text files with `staged_files`
(see [Antigravity text files](#antigravity-text-files)), and removes both when
the turn leaves it. The paths go into the prompt relative to `working_dir`, so
options that make Codex run elsewhere (`-C`, `--cd`, `--worktree`, remote exec)
are refused. A cancel or timeout kills and reaps Codex before the files go. Every
[sandbox mode](https://learn.chatgpt.com/docs/sandboxing) lets Codex read its
working directory, so no permission is relaxed. Codex 0.162.1 (macOS) read a
file in the git-ignored directory with `cat` in a live check. A retry for a
missing thread uses the same files.

### Codex file output

`file_output=True` runs every Codex turn under `_owned_stream`, even without
attachments. The deadline covers the context lock, file preparation, process
startup, execution, any stale-session retry and collection. Text-only requests
keep their command and retry rules. Direct Python invocations sharing a
`context_id` share the lock but have distinct task IDs, so `close()` can
stop both the active turn and any waiters. The runtime waits for a late
spawn and reaps a canceled process before releasing the turn's files.

Inside the lock, `_file_output.outbox` creates a private, git-ignored
`.a2a-out-<random>/files` under `working_dir`. The prompt names it after
any input files. A retry keeps the same paths but clears the outbox before
restarting Codex. Only a successful run is collected. In output mode
`turn.failed` is final, but an `error` can be a reconnect notice. It fails
the turn unless followed by `turn.completed`, even if there was partial
text. A `turn.completed` event permits files without a text reply; without
files, text or a skipped-file notice, the turn fails.

The reader takes regular files in name order, never descends into folders
and skips links. On POSIX it keeps the directory open across the run, opens
entries relative to that descriptor without following symlinks and checks
the opened file before reading. Platforms without directory descriptors
check paths instead, which cannot prevent concurrent replacement. These
checks are not a sandbox: the agent itself can copy anything it can read.

At most 10 files, 10 MiB each and 16 MiB in total, go into `AgentMessages.files`
as `raw` parts. A skipped entry costs no quota. The last message names up to
10 skipped entries and gives the remaining count. Client output-mode filtering
happens later, in the executor. File operations run in workers; cancellation
waits for the worker, then removes the outbox before releasing the lock.

### Antigravity text files

With `file_input=True`, `AntigravityAdapter` accepts inline text files next to
a text prompt. `_file_input.py` checks every part before anything is written,
saves the files and builds the prompt; the checks of the options and of the
files are shared with image input (`_image_input.py`). Both `invoke` and `stream`
run one streaming path, `_file_turn`, inside `_owned_stream`, so cancel,
timeout and close can stop it while a caller holds a chunk. Text-only turns
keep their own path unless file output is enabled.

Each turn has a directory of its own, directly in the working directory:

```
<working_dir>/.a2a-files-<random>/   0700, tempfile.TemporaryDirectory
    .gitignore                       "*", so Git ignores the directory and this file
    0.md  1.csv ...                  0600, O_CREAT | O_EXCL
```

There is no shared parent directory: a new random name never adopts or follows
something already there. The prompt is the message's text, then the relative
paths in message order. Client filenames are not used. `agy` 1.5.13 (macOS)
read a git-ignored file with its `read_file` tool in a live check of this
layout and prompt; other versions are not checked.

A turn ends in this order: kill `agy` if it still runs, wait until it is
reaped, remove the directory, release the context lock. Writes and removal run
in a worker thread that a cancel waits for, and a queued turn writes nothing
until it holds the lock. The wait for the process can be cut short in two
cases: `_wait_reaped` gives up after 5 seconds, and a cancel or the turn's
deadline that arrives while an `agy` error is already being reaped skips the
rest of the wait. Only `_owned_stream` times the turn; the base runtime gets no
deadline, since two timers could interrupt each other's cleanup. After `agy`
exits by itself, a tool it left running is not killed. A failed removal
logs a warning and keeps the turn's result, because the reply is already sent.
A crash or `kill -9` leaves the directory behind. Nothing sweeps old
directories at startup, since a second server may use the same working
directory.

The turn passes `build_command` to the base runtime, so the command is not
logged, a late process start is joined and killed, and a silent failure is not
retried. The adapter's own errors and log lines never hold a file's path or
content; the agent's reply, which may quote either, is sent and logged as in
any turn. A failure while saving the files or running `agy` is reported by
exception type only, so a missing `agy` shows as `(FileNotFoundError)` and a run
that printed no text at all as `(RuntimeError)`. Two fixed messages stay
readable in the log: a run that printed text but no `result` event, and a run
whose text is blank. A prompt over the argument limit fails, with or without
files, with a `UserFacingError` that names the limit.

The adapter does not detect a file that `agy` skipped. The run still exits 0
and prints a notice on stderr, but its wording is undocumented and covers every
tool, the agent may have read the file another way, and by then the reply is
already streamed. The prompt asks the agent to say when it cannot read a file.

### Antigravity images and PDFs

`file_input` also takes PDFs, and `image_input` takes images. Both are saved,
listed in the prompt and removed exactly like text files, in one numbering
(`0.png`, `1.pdf`, `2.csv`): `agy --print` and its stream-json input carry only
text, and `read_file` opens images and PDFs since `agy` 1.6.1 (its changelog). `agy acp` takes
real attachments, but is another protocol with sessions and permission requests
of its own.

`_staged_inputs` checks the files in a worker thread, since decoding an image can
take long, and one message at a time, so that only one is being decoded. It does
so under the context lock: before it, the conversation's next message could
overtake this one. A bad file therefore fails when its turn comes. Missing text
and "not enabled" are still checked before the lock.

`_checked_files` refuses a PDF that contains `/Encrypt`, before `agy` starts,
because a locked one blocks the conversation (next section). The entry stands
unencrypted in the trailer or the cross-reference stream's dictionary. A PDF that
opens without a password but restricts printing is refused too, since telling them
apart needs decryption, and so is one with that word in an uncompressed part. The check is not in the shared `_image_input.py`: Claude Code
takes a refused file out of its session itself.

Live check on 2026-12-30 with `agy` 1.6.6 (macOS, consumer login, a Gemini model):
`read_file` opened PNG, JPEG, WebP and GIF files, a PDF with 260 pages of pictures
(in page ranges) and one of 10 MB, all in the git-ignored directory. Other accounts
and models were not checked.

### Antigravity blocked conversations

When the model API refuses a file, `agy` 1.6.6 ends with `ERROR` and exit code 3
but keeps the file in its history and sends it again with every message, so a
text-only message fails the same way (live check with a password-protected PDF;
[antigravity-cli#2965](https://github.com/google-antigravity/antigravity-cli/issues/2965)).
Headless `agy` can neither fork nor rewind a conversation. On that error
`_drop_blocked_conversation` removes the stored conversation, under the context lock,
and fails the task with a `UserFacingError`; the next message starts a new one. It
covers every run, with or without attachments: `agy` can open such a file in the
project itself, and a canceled turn can leave one behind. The message is not sent
again automatically, since the turn may have run tools and a reply without the history
would look normal.

The match is one phrase of the API's own text. Some files are refused with only
"Request contains an invalid argument.", which other faults share, so those
conversations stay blocked and the client has to start a new one.

### Antigravity file output

`file_output=True` uses `_file_turn` for every message. The adapter creates
the [shared outbox](#codex-file-output) under the context lock, after any
input files. Its relative path and instruction follow the input list in the
same `--print=` argument and count toward the byte limit. The prepared
command is never logged. A resumed run that fails silently is not replayed.
Direct calls share a lock for the conversation but have distinct task IDs.

`agy` can end a step with just a newline. The adapter holds initial whitespace
until a visible delta arrives, so a newline neither hides `result.response`
nor turns a file-only response into text that bypasses output filtering.
Collection requires a `SUCCESS` result and exit code zero. Without text,
files or a skipped-file notice the turn fails. After cleanup and lock release,
`stream()` sends the notice and `raw` parts; `invoke()` returns the joined
deltas and notice as a string with `.files`.

### DeepSeek Harness SDK inline images

The SDK adapter serializes both kinds of input under its single turn lock.
Text remains a string. The same worker that runs the SDK validates images
before opening a session, then builds one ordered list of text blocks and
`{type: "image", data, mimeType}` blocks. A queued image cancellation never
closes another turn's runtime. An active SDK cancellation interrupts the
blocking subscription by closing the runtime. Cancelling the caller while
the runtime is closing does not interrupt that cleanup. Only an idle exit detected
before submission allows relaunch. An incomplete image turn, or one without
a reply (text or output files), fails even after streamed progress.
Never report raw SDK errors while images or files
are enabled: a later text failure can include earlier stderr.

The [rc2 SDK server](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.1-rc.2/packages/sdk/server/src/server.ts)
uses the initialized route even for resumed sessions. The adapter requires
the stock `deepseek-official` / `deepseek-flash` image route, with `sdk`
or `sdk-minimal` and no explicit patches. The runtime's attachment store
replaces encoded blocks with durable references. Runtime overrides remain
the operator's responsibility; Python cannot inspect the resolved catalog.
The minimum-version CI gate uses the real `0.2.1rc2` Python client over
fake pipes and checks notification correlation as well as the wire bytes.
It does not run a native agent or validate model inference.

### DeepSeek Harness SDK text files

The SDK takes only text and images (its server README: "raster images, not
general file uploads"; read in 0.2.1-rc.2 and 0.3.0-rc.5). With
`file_input=True`, `DeepSeekHarnessAdapter` therefore saves text files with
`staged_files` (see [Antigravity text files](#antigravity-text-files)), as the
harness itself does for files attached in its own apps: it stores them and gives
the model a path. This works with any provider, model and profile that can read
files.

`_attachment_turn` serves images and files, alone or together. The files are
saved only once the turn holds the lock, and their paths are appended to the
last text block. The paths are absolute, because a session can have moved to
another working directory. A turn ends in this order: close the runtime if the
turn was cancelled, timed out or failed without an answer from the runtime,
remove the files, release the lock. `close()` cancels these turns and lets each
one close the runtime itself, which keeps that order on shutdown. A runtime that
exited while idle is relaunched before the prompt is sent, with the same files.

### DeepSeek Harness SDK file output

With `file_output=True`, `_attachment_turn` also owns text-only turns. It
creates the [shared outbox](#codex-file-output) under the turn lock and
appends its absolute path to the prompt, or as a final text block after
any input attachments. A resumed session may have changed directories.
The SDK only relaunches a dead runtime before submission, so an idle exit
does not require a second folder or a second prompt.

Only `finish_reason == "completed"` without a `turn/end` error allows
collection. A reply needs text, files or a skipped-file notice. The same
deadline covers queueing, input preparation, the SDK call and collection.
On cancellation during the SDK call, the runtime closes before input and
output directories are removed. On success, cleanup and lock release
precede file delivery. `invoke()` returns the final text with `.files`;
`stream()` sends progress as before, followed by any final text not already
reported, the skipped-file notice and `raw` parts. It checks cancellation
and the deadline between parts.

### DeepSeek Harness headless files

Headless `dsh` takes one text task and has no option for files, so
`DeepSeekHarnessHeadlessAdapter` uses the same two folders in the working directory:
`staged_files` for `file_input` and `image_input` (see
[Antigravity text files](#antigravity-text-files)) and the
[shared outbox](#codex-file-output) for `file_output`. This follows the source of `dsh`
0.2.1rc2 and is tested with a fake CLI, not with the real one: `read` and `read_image`
open any path, and the default `workspace-write` mode lets the agent write below the
directory `dsh` starts in. The paths in the prompt are absolute, since the agent has a
tool that changes its working directory.

`_file_turn` runs under `_owned_stream`, for a message with attachments when an input
option is on and for every message with `file_output`. There is no lock per
conversation: turns share no session and no folder. Only the check of the attachments,
which decodes images, runs for one message at a time. `DSH_HOME` is created right before
`dsh` starts, so a refused message leaves nothing behind. Collection needs exit code 0,
which `dsh` gives only for a completed turn. A completed turn without text prints an
empty line, so `_run_subprocess` gets `allow_empty_text`, and the turn fails after
collection if there is no text, file or notice.

On a stop the runtime kills `dsh` and the commands it started in sessions of their
own, waits for `dsh`, and then the folders are removed. Only `_owned_stream` times the
turn.

`dsh` prints the model's reasoning on stderr, which can quote a file. So a turn with
attachments passes `build_command`, which keeps stderr out of the runtime's error, and
fails with one fixed `UserFacingError`. A turn with only `file_output` on fails like a
text turn, with `dsh`'s stderr in the log.

The constructor sets `_image_policy` and an instance `_rejects_attachments = False`
only when an input option is on. A disabled policy would make `_check_card_images`
refuse the card of a subclass that reads the files itself and lists image types.

### OpenClaw files and images

`openclaw agent` takes only text and has no option for files, so `OpenClawAdapter`
saves text files and images with `staged_files` (see
[Antigravity text files](#antigravity-text-files)) in `working_directory` and names
them in the prompt. The agent opens them itself, in the Gateway's process, so the
paths are absolute, and OpenClaw has to run on the same machine as the same user,
without a sandbox. The operator sets `working_directory` to the agent's workspace,
where OpenClaw also loads images named in the prompt by itself. The adapter cannot
check any of that; a wrong setup shows only in the agent's answer. This follows the
source of OpenClaw 2026.12.25 and is tested with a fake CLI, not with the real one.

A message with files runs in `_file_turn` under `_owned_stream`, which owns the turn
and times it. The run gets an infinite `deadline`, with which the runtime also stops a
CLI that is still starting. The owned turn itself takes the lock that text messages
take in `invoke()`: one per OpenClaw session, or one for the whole server with
`local=True`. So the wait for the lock counts towards the timeout, and the lock is held
until the turn has ended, also when the caller is gone. A turn ends in this order: ask
the CLI to stop and wait for its exit (up to `_stop_grace`, none with `local=True`),
remove the files, release the lock. Work that goes on in the Gateway after the CLI has
ended no longer finds the files.

OpenClaw's own error can quote a path or file. The turn replaces it with a neutral
`RuntimeError`, raised outside the `except` block, so that the original is not in
`__context__` either. The advice for a turn that OpenClaw did not start, the missing
executable and "Could not save the files" quote neither and pass through. The turn does
not pass `build_command`: with it the runtime skips `_extract_error`, which gives that
advice. The logged command holds no path, since the prompt goes to stdin.

As in headless DeepSeek Harness, `_image_policy` and an instance
`_rejects_attachments = False` are set only when an option is on.

### Hermes files and images

Hermes runs in the server's own process, in a pool thread that can outlive the request:
a cancel, a timeout or `close()` only asks it to stop. So a turn's files belong to that
thread, not to a coroutine as with `staged_files` elsewhere. `_run_agent` checks the
attachments, saves the text files, calls `run_conversation()` and removes the folder,
all in the thread. The conversation's lock is released after that. Decoding is bounded
by `max_workers` and counts towards `timeout`.

Text files go below Hermes's `cache/documents`, where its own gateways save documents.
Hermes mounts or copies that folder into its sandbox, and `to_agent_visible_cache_path()`
gives the path there. `None` means that the sandbox does not have it, and the message is
refused. Images are not saved: they go as `image_url` parts after the text. Hermes drops
images its provider refuses and goes on, so the text asks the agent to say if it has
none. This follows the source of Hermes 1.1.2 and is tested with a fake, not with the
real one.

Every stop goes through `_Turn.interrupt()`, which sets a flag first. The thread checks
it before the check, before saving and before the run (`check_open()`). A stop after the
last check reaches Hermes as an interrupt, which it keeps if the run has not begun. In
the thread this takes the place of `_check_open()`, as it also covers cancel and
timeout. `kill_children_now()` does nothing for Hermes, so Ctrl+C reaches only streamed
turns, whose streams the server cuts.

`close()` shuts the pool down before it interrupts, so that a freed worker takes no
queued turn. A turn that gets the lock later, or arrives later, fails at `_check_open()`
before it reads the history or makes an agent. After SIGTERM the process does not wait
for pool threads, so `close()` waits up to `_CLOSE_WAIT` (5 seconds) for turns with
attachments, also those whose request is gone.

Hermes can report a failure next to an answer that quotes it. A turn with attachments
fails on any of `failed`, `error`, `failure_reason` and `interrupted`, with a neutral
`RuntimeError` that names the step, raised outside the `except` block as for OpenClaw.
Text turns return such an answer as before. `_image_policy` and `_rejects_attachments`
are set as for OpenClaw.

### Pi and omp RPC inline images

The turn gate queues image requests **before** decoding, under their original
deadline, first for the conversation's turn and then for a place. Cancelling a queued request does not abort the active session.
Closing waits for any in-flight decoder. Both writers recheck time while
holding the write lock; even completed turns cannot deliver buffered image
responses after their deadline.
Pi retires its RPC process on rejected image prompts because uncorrelated
events can precede the acknowledgement. Image-mode capability checks omit
upstream diagnostics.
RPC startup uses the owned spawn helper: even repeated cancellation waits
for a late child to be killed and reaped before releasing its group. Cancel
and close join the in-flight startup or model check before returning; neither
sends a prompt. Closing during the check reports shutdown, not a model error.
Pi's deadline callback, prompt and shutdown join the same process teardown.

`PiAdapter` and `OmpAdapter` apply the same shared MIME/count/bytes/decoder
policy under the turn lock, holding a place, before starting the RPC process. Text comes
from the current request's `get_user_input()` joining rules, not the separate
`user_input` argument; Pi and omp send text first and then the ordered image
blocks (`{type: "image", data, mimeType}`) in one prompt JSON frame. A pure
image request sends an empty message and the images. Their wire references
are [Pi 1.10.0](https://github.com/earendil-works/pi/blob/4a904a4d41804ebf57cafabcd722b2be39e46239/packages/coding-agent/docs/rpc-commands.md),
[omp 19.4.1](https://github.com/can1357/oh-my-pi/blob/v19.4.1/packages/coding-agent/src/modes/rpc/rpc-types.ts)
and [omp 19.6.1](https://github.com/can1357/oh-my-pi/blob/v19.6.1/packages/coding-agent/src/modes/rpc/rpc-types.ts),
RPC v1. They do not negotiate v2.

Image mode requires `--no-extensions` because extensions can consume a prompt
or replace image blocks. It rejects extension/hook flags and checks the active
model's `get_state.data.model.input` contains `"image"` before every image
prompt. A missing or non-list input capability is rejected; switching back to
a visual model is allowed without restart. Slash commands are rejected for
image prompts. Pi additionally requires the prompt response disposition
`started`; `handled`, `queued`, missing or unknown dispositions fail and
retire the process instead of releasing unrelated events. The Pi reader checks
that the first user `message_start` contains the expected number of image
blocks before accepting assistant output or settlement, and strips image data
from queued events. This verifies the runtime received blocks, not that a
model reasoned over them.

Both RPC processes check the complete serialized prompt frame, excluding the
trailing newline, against a 64 MiB project cap before acquiring the write lock;
Pi also uses a 128 MiB stdout line limit in image mode (the default remains
10 MiB). A rejected frame is never partially written and does not retire the
process. The write lock re-checks task cancellation immediately before the
first stdin write. Image-enabled processes drain stderr without storing a tail,
so a later plain turn cannot surface an earlier image turn's stderr.
omp also omits raw decoder, parse and prompt rejection diagnostics for
the lifetime of an image-enabled process. Pi and
omp do not replay accepted turns. Their paused streams release resources on
close before the generator is resumed.

### Pi and omp RPC text files

Pi's and omp's RPC prompts carry only text and images. With `file_input=True`,
`RpcPoolAdapter` therefore saves text files with `staged_files` (see
[Antigravity text files](#antigravity-text-files)) and appends their paths to the
text. The paths are absolute, because a session can have moved to another working
directory. Messages without attachments keep their own path unless file output is
enabled.

While file input is on, a message with attachments, images included, runs under
`_owned_stream`, like one with an outbox (below):
`RpcTurnGate` checks the whole message once the turn holds its conversation's gate
and a place, `_turn_input` then writes the files, and both happen before a process
is started or used. A turn that fails while the process goes on running, or
succeeds, removes the files once the agent has ended the turn; any other end stops
the process first. Then place and gate are released. As with an outbox, Pi must
have started the prompt, a turn without text fails, and the process never reports
or logs the agent's diagnostics. That holds for the process's whole life, so for
messages without files too.

### Pi and omp RPC file output

With `file_output=True`, `RpcPoolAdapter` runs each message under
`_owned_stream`, whose one deadline covers queueing, startup, the turn and
collection. A message that starts with `/` keeps the plain path: it must reach
the agent unchanged. `_turn_input` creates the
[shared outbox](#codex-file-output) once the turn holds its conversation's gate
and a place, and appends the absolute path after the text and the paths of
attached files (the gate has replaced the text by then if there are attachments). `RpcFileTurn` holds what belongs to
one message, since the process and its session go on to the next one.

There is no process exit to wait for, so the agent's own end of the turn permits
collection: Pi's `agent_settled` without `aborted`, or omp's completed
`prompt_result` and, if the session was not settled then, its later settlement
with no failed background run. The outbox is read before the gate is released.
Without text, files or a skipped-file notice the turn fails. If Pi retried a
failed model request and then ended well without new text, only a file counts as
the answer; otherwise the error stands. Pi must have started the prompt:
`handled` or `queued` closes the process. A cancel or timeout stops the
owner, which ends the agent's turn and process before the outbox is removed, also
while the caller is paused. Outbox, place and gate are released before `stream()`
yields the notice and the `raw` parts; `invoke()` returns `AgentMessages` with
`.files`. As in image mode, the process never reports or logs the agent's
diagnostics, which could quote the prompt. The deadline also covers taking a
failed request out of omp's session: at the deadline omp is closed instead, the
task is reported as timed out, and the next start takes the request out.

### CLI session persistence and resume

The saved session store keeps the 10,000 most recently used conversations and
evicts the oldest first. A conversation idle behind 10,000 newer ones starts
fresh instead of resuming; the CLI's own transcript is untouched. Stores
written by earlier versions have no usage order: an oversized one keeps the
conversations first seen most recently.

A call without a `context_id` (`context_id=None`, as in direct Python use
`adapter.invoke(text)`) is one-off: the subprocess runtime is given
`context_key=None`, so it resumes no saved session and stores none of the
session the run returns — no store entry, no disk write, and no eviction of a
named conversation at the cap. The adapter derives only a transient identity
(for the per-context lock and the task-id fallback) from a fresh UUID; that
identity is not the session key. Claude Code, Codex and Antigravity apply
this in both `invoke` and `stream` (Codex has no `stream`); Antigravity's
empty-output save goes through the same guarded `_remember_session(None, …)`,
which is a no-op. Stores written before this change may contain a `_default`
entry saved by context-free calls: it is loaded unchanged and is now honored
only when a caller explicitly passes `context_id="_default"`, which resumes
and updates that entry as any named context. Context-free calls simply ignore
it; there is no migration or deletion, so history relied on through the old
shared `_default` key stays reachable by passing `"_default"` explicitly.

A session is saved when its run has finished. A conversation that has none yet
also gets it as soon as the CLI names it (`_session_id_in(line)`: claude's `init`
event, codex's `thread.started`), so a first message that is canceled, timed out
or crashed is not forgotten. A stopped later run never replaces the saved
session. What the CLI had written of the stopped turn is up to the CLI.

A resumed run whose session no longer exists is retried once without resume
and the stored session is dropped. If the adapter was stopped meanwhile, the
turn fails instead and keeps its session, since a CLI that the stop killed can
look the same. For text turns a missing session is detected when the
run failed with no output at all; an adapter can override
`_is_stale_session_error(stdout_text, stderr_text)` to recognise its CLI's
own message (Claude Code does), or pass `retry_if(stdout, stderr)` for one run.
Codex does that: the message must name the resumed thread, and stdout may hold
nothing but such errors, so a turn that had started is not run again. A streaming run is never retried after
output reached the client, and a Claude Code invoke is never retried once its
transcript shows work started (assistant text or tool activity), even when a
zero-exit `is_error` result carries the stale-session message. Both paths
share one event-level predicate (`_event_shows_started_work`) for what
counts as work started, so invoke and stream cannot drift apart.

### AdapterAgentExecutor (`executor.py`)

Bridge between `BaseA2AAdapter` and A2A SDK's `AgentExecutor`:

- Extracts `user_input` from `RequestContext.get_user_input()`
- `rejects_attachments` tells the server that the adapter cannot read `raw` and `url` parts (`adapter._rejects_attachments`). `_RequestHandler._check_send` then refuses such a message (`-32005`, HTTP 400 on REST) before a task exists, so a paused task stays paused. The error names the part's number and nothing the client wrote. It is set for the built-in adapters that pass the agent only text, `N8nAdapter` unless `multimodal_mode` is on, and `AntigravityAdapter`, `ClaudeCodeAdapter`, `CodexAdapter`, `DeepSeekHarnessAdapter`, `DeepSeekHarnessHeadlessAdapter`, `HermesAdapter`, `OpenClawAdapter`, `PiAdapter` and `OmpAdapter` unless `image_input` or `file_input` is on. Adapters with image or file input on check their own attachments and fail the task. It is off in `BaseA2AAdapter`, so a custom adapter still gets the parts; a subclass of any of these built-ins that reads them must set it to `False`, as a class attribute. With another request handler the executor fails the task itself (the `UserFacingError` "Attachment input is not enabled.")
- Puts a copy of the user's message into the `history` of the new task it enqueues, with the content or link of each file emptied (the name and type stay; a link can hold a signature). The SDK adds the rest: a follow-up message as it was sent, with its files, and each earlier status message when the next status arrives. So `history` holds, in order, the user's message, the agent's progress messages, and after a question the question and the reply; the last answer or open question is only in `status.message`. A message that reuses a `messageId` already in the history is not added
- Calls `adapter.invoke()` or `adapter.stream()`
- Converts results to A2A events via `TaskUpdater`
- Makes the agent's last message the result. Adapters that know where a message begins say so with `AgentMessages` (`base_adapter.py`): `invoke()` returns all messages in one, `stream()` yields `AgentMessages("", text)` at the start of each later one. Nobody knows while it streams which message is the last, so text always goes into the artifact at once; when the next message begins, the finished one is sent as a `working` status message (the SDK moves it to `history`) and the first new piece has `append=False` with the same artifact id. A blank message is neither progress nor the result. After a cancel during the progress message no new text is sent. Claude Code, Codex, DeepSeek Harness (SDK), Pi and omp do this. As a string `AgentMessages` is the messages with a blank line between them, which is what Python callers of `invoke()` and `stream()` see
- Honours the client's `SendMessageConfiguration.accepted_output_modes` (both wire versions). With no list, or only blank entries, nothing is filtered. Otherwise `url`, `raw` and `data` parts are kept only if an entry is `*/*`, their exact media type, or their major type's `type/*`; text (a `str` or a text part) always passes. Entries are lowercased with MIME parameters dropped; a bare token means `token/*` (`text` → `text/*`, so a raw `text/html` or `text/csv` file part passes `["text"]`) and `*` means `*/*`; parameters such as `q=0` are ignored; a comma-joined entry matches nothing. A part's type is its `media_type` without parameters; an untyped data part counts as `application/json`, and an untyped `url`/`raw` part matches only `*/*`. On `invoke()` the filter runs after empty parts are dropped; if it removes every part, the run fails with the `UserFacingError` "The agent's response has no parts in the accepted output modes." (the adapter has already run). On `stream()` a rejected chunk is skipped like an empty chunk, so it is never sent; if every non-empty chunk was rejected (and the stream did not pause), the run fails the same way before any artifact event. An `InputRequired` message is filtered too, falling back to `[Input required]`. Dropped parts are logged as counts by media type, never URLs, filenames or bytes. Requests are never rejected up front against the Agent Card
- An `InputRequired` result from `invoke()`, or as the last item of `stream()`, ends the run with `TaskUpdater.requires_input()` (its message as the status message) instead of `complete()`; streamed output stays in the closed artifact. The task stays open, and the client's reply to it runs the adapter again
- Handles errors → `TaskUpdater.failed()`. Exception text never goes to the client by default, because it can hold URLs, paths, tokens or tool output. The client gets `Agent execution failed (task <id>). Details are in the server log.` (`Cancel failed …` on the cancel path). The task id is the correlation id: a failed task is terminal and ids are server-generated. The server log keeps the message and traceback; the CLI's failed row shows the full task id and the error at every verbosity, but its traceback needs `--debug`. `UserFacingError` messages, and all messages with `expose_error_details=True`, are sent as `<prefix>: <text>`. An adapter's own deadline (`AgentTimeoutError`) is user-facing too: a client can act on it and the text holds only a number of seconds. Other timeouts, such as n8n's or httpx's, hold URLs and stay generic
- Handles cancellation → `adapter.cancel()` + `TaskUpdater.cancel()`; the run is still going while `adapter.cancel()` works, and the SDK interrupts it when the executor's `cancel()` returns. If `adapter.cancel()` raises, the executor interrupts the run itself and waits, bounded, for it to unwind: if it stopped, the task is canceled (the adapter error is logged); if not, the executor sends a single failed state with a "Cancel failed …" message and does not re-raise, so `tasks/cancel` returns that failed task rather than a JSON-RPC error. "Stopped" means the adapter's `invoke()` returned or raised, or its `stream()` generator was closed (generators nested inside it are left to the event loop); an adapter that starts remote work must stop it in `cancel()` or on `CancelledError`. An `execute()` that ends meanwhile waits for the cancel to finish, so this holds when `adapter.cancel()` awaits. While a cancel is in progress, `execute()` sends no terminal state and no late artifact (an error, or a result the adapter returns after `CancelledError`, is dropped); if `execute()` already sent its terminal state, the cancel sends none. Each run sends at most one terminal state. A task waiting for input (no `execute()` in flight, state input-required or auth-required) is canceled at once, before `adapter.cancel()` runs: the canceled state makes the SDK's idle producer close its queues, and if the SDK interrupts it in the middle of that, the task stays in memory. With nothing running the task is canceled whatever `adapter.cancel()` does (its errors are only logged)

### Server Layer (`server.py`)

Three public functions:

- **`to_a2a(adapter)`** — adapter → ASGI app (wires executor + handler + Starlette)
- **`serve_agent(adapter, port)`** — `to_a2a()` + an in-process `uvicorn.Server`.
  Ctrl+C (or a terminal hangup, SIGHUP) stops running CLI agents and everything they started immediately
  (`adapter.kill_children_now()` from the signal handler; a CLI with `_stop_grace` gets that long); SIGTERM lets
  in-flight requests and streams finish within uvicorn's graceful timeout (none
  by default), then the lifespan's `adapter.close()` stops what is left. With Hermes it
  waits up to 5 seconds for turns with attachments; a Ctrl+C after the SIGTERM skips it.
  sse-starlette would cut every stream on SIGTERM, so `_ReadyServer` hides the
  signal from it until a second signal, or until for 2 s the
  only open requests were `SubscribeToTask` streams that nobody will end (the
  task waits for input, or an earlier process left it unfinished). Apps
  served by another ASGI server get only the lifespan `close()` and an `atexit`
  fallback; under uvicorn, sse-starlette cuts their streams on SIGTERM.
- **`build_agent_card(adapter)`** — `adapter.get_metadata()` → `AgentCard`. `AdapterMetadata.extensions`
  (dicts with `uri`, `description`, `required`, `params`) become the card's
  `capabilities.extensions`, for
  [A2A extensions](https://a2a-protocol.org/latest/topics/extensions/) such as
  data-only card fields. `AdapterMetadata.signatures` (or `signatures=` on
  `build_agent_card` / `to_a2a`) attaches detached RFC 7515 JWS signatures
  (`protected`, `signature`, optional `header`) under `signatures` on the served
  card (`/.well-known/agent-card.json` and `/.well-known/agent.json`).

A message to a task that is still running is refused with `-32004` (HTTP 400
on REST). The SDK would queue it, answer it with the result of the run before
it, and then run it unseen. `_RequestHandler._claim` checks this before the SDK
sees the message. `AdapterAgentExecutor.claim()` reserves the task's next run,
so of two replies to a paused task only one passes; the claim ends when
`execute()` begins or the request fails. While the SDK still stores or delivers
the last result, a reply waits; if the task is canceled meanwhile, it is
refused too. The stored state is not used: it can stay `working` after a run
is over, for example when the store failed. The SDK has no public way to ask
whether it is done with a run, so `_claim` reads private fields of its
`ActiveTask` and of that task's event queue; the CI job for the newest SDK shows
when they change.

`_sdk_privacy.py` wraps the SDK's POST routes, for its private diagnostics and
for two JSON-RPC rules:

- A 0.3 method name in a 1.x request (by the `A2A-Version` header) is an unknown
  method, `-32601`. The SDK would try its 0.3 adapter first and answer "Invalid
  params" or "Internal error".
- A request without an `id` is a notification. The SDK runs it as usual, but the
  client gets HTTP 204 and no body, for errors too. So `SendMessage` still
  answers when the run ends, and a stream is dropped unread after its first event
  while the run goes on. An error is logged as one warning with its code. A 0.3
  request without an `id` keeps its error, because the SDK cannot run it.

`serve_agent()` binds `127.0.0.1` by default (unauthenticated). `to_a2a(auth_token=...)` /
`serve_agent(auth_token=...)` add a pure-ASGI bearer-token middleware,
outermost (before the activity middleware, which buffers and may log request
bodies). Only GET/HEAD of the two agent-card paths stay public; every other
route, including ones the SDK adds later, needs `Authorization: Bearer
<token>` and gets 401 otherwise. The generated card declares the bearer
scheme. Serving a non-loopback host without a token logs a warning. The
token never reaches CLI children: `A2A_AUTH_TOKEN` is removed from their
environment unless the adapter's own `env_vars` set it. The server is
single-tenant: `auth_token` is one shared secret and does not set
`scope["user"]`, so all authorized callers share one task store and one
`contextId` session namespace; multi-user authentication and tenant isolation
belong in an upstream service.

Push notifications are opt-in (`push_notifications=True`). The card's
`capabilities.push_notifications` is the single switch: when it is off,
`to_a2a` passes the SDK no push store and no sender (the SDK stores inline
configs whenever a store exists), and `_RequestHandler._check_send` refuses a
message with an inline config (`-32003`, HTTP 400 on REST), which the SDK would
silently ignore. When it is on, the adapter's config store
rejects URLs that are not http(s), point at `localhost`, or resolve to any
non-public address (loopback, private, link-local/metadata, CGNAT,
IPv4-embedding IPv6 forms such as mapped and NAT64, site-local, multicast)
unless `allow_private_push_urls=True`. The client gets one generic
"Rejected push notification URL" error (`-32602` on JSON-RPC, 400 on
REST); the reason
and any resolved address go only to the server log. Against DNS rebinding, the
push client's network backend resolves each new connection's host once,
rejects it if any address is non-public, and connects to the checked IP while
keeping the hostname for the `Host` header, SNI and certificate checks.
Redirects are not followed (and a followed hop would open a new, re-checked
connection). The push client does not use `HTTP(S)_PROXY` env vars unless
private URLs are allowed. Checked addresses are tried one at a time in resolver
order within one connect timeout (no happy-eyeballs racing), so a host whose
first address silently drops packets can time out instead of falling back.

### CLI Entry Point (`cli.py`)

The `a2a-adapter` console script is intentionally thin:

- Supports `pi`, `omp`, `codex`, `claude`, `antigravity`, `openclaw`, and `dsh` (DeepSeek Harness)
- Resolves the working directory and A2A server settings
- Passes native agent arguments after `--` into the selected adapter
- Rejects protocol/session flags owned by the adapter
- Calls the same `serve_agent()` used by Python SDK consumers
- `--auth-token` (or `$A2A_AUTH_TOKEN`, which the CLI then removes from its
  own environment) turns on bearer-token auth
- `--push-notifications` / `--allow-private-push-urls` turn on push and allow
  private receivers; unset flags keep the SDK defaults
- `--expose-error-details` sends exception text to clients and logs a warning

Hermes is not a v1 CLI target because `HermesAdapter` is an in-process gateway
adapter rather than a local CLI subprocess adapter. `dsh` is a target because
`DeepSeekHarnessAdapter` drives a local `dsh` subprocess like Pi; its SDK takes
no native argv, so the subcommand exposes explicit options and rejects
arguments after `--`.

### Loader (`loader.py`)

Registry pattern for config-driven deployments:

- **`load_adapter(config)`** — factory: `{"adapter": "n8n", ...}` → `N8nAdapter(...)`
- **`register_adapter(name)`** — decorator for third-party adapters
- Built-in map + user registry, with lazy imports

## Framework Adapters

Each adapter extends `BaseA2AAdapter` with framework-specific logic:

| Adapter | Core Logic | Streaming |
|---|---|---|
| `N8nAdapter` | HTTP POST to webhook + retry | No |
| `LangChainAdapter` | `ainvoke()` / `astream()` with output extraction | Yes (auto-detected) |
| `LangGraphAdapter` | `ainvoke()` / `astream()` with state delta streaming; an `interrupt()` pause becomes `INPUT_REQUIRED`, and the reply to that task resumes the graph with `Command(resume=...)` | Yes (auto-detected) |
| `CrewAIAdapter` | `kickoff_async()` with sync fallback | No |
| `ClaudeCodeAdapter` | `claude` subprocess + stream-json parsing and resume; optional outbox | Yes |
| `CodexAdapter` | `codex exec --json` subprocess + thread resume | No |
| `AntigravityAdapter` | `agy --output-format stream-json --print=<message>` subprocess + `--conversation` resume; optional outbox | Yes |
| `OpenClawAdapter` | `openclaw agent --json` subprocess; OpenClaw's Gateway runs the turn, and a cancel stops it there. With `local=True` the CLI runs the turn (`--local`), one at a time for the whole server. With `media_output`, public `https` media references become URL parts. Optional text files and images, saved in `working_directory` | No |
| `HermesAdapter` | Gateway pattern: `SessionDB` + `AIAgent.run_conversation()` in a thread pool; requires Hermes on `PYTHONPATH`. A canceled run keeps its conversation's lock until its thread ends, so the next message waits, with no limit, for a tool call that has not returned. Optional text files, saved in Hermes's `cache/documents`, and native images | Yes (callback → queue) |
| `OllamaAdapter` | Wraps `OllamaClient` HTTP client (`/api/chat`) | Yes (NDJSON streaming) |
| `PiAdapter` | One `pi --mode rpc` process and session per conversation, kept open between turns; optional outbox | Yes (JSONL events) |
| `OmpAdapter` | One `omp --mode rpc` process and session per conversation, kept open between turns; the stdout reader drives each turn's state, one abort per turn, then a kill; optional outbox | Yes (JSONL events) |
| `DeepSeekHarnessAdapter` | One `deepseek-harness-sdk` runtime (`dsh` over stdio JSON-RPC) on a single worker thread; one durable session per `context_id`; streams each assistant message | Yes |
| `DeepSeekHarnessHeadlessAdapter` | `dsh --profile headless` subprocess, task on stdin; stateless by design, every turn is a fresh dsh session; optional outbox | No |
| `CallableAdapter` | Direct function call | Optional |

**Input pipeline (all adapters):** `input_mapper` > JSON parse > `input_key` fallback.

## What the A2A SDK Handles (not us)

| Concern | SDK Component |
|---|---|
| JSON-RPC 2.0 parsing | `DefaultRequestHandler` |
| Task lifecycle (working → completed/failed/canceled) | `TaskUpdater` + `TaskStore` |
| SSE streaming transport | `DefaultRequestHandler` + `EventQueue` |
| Concurrent request handling | `asyncio.create_task()` per request |
| Task persistence | `InMemoryTaskStore` (pluggable). The default keeps the 1000 newest finished tasks, each with its `history` (the prompts, but no file of the first message), and at most 256 MiB of files in them (the newest finished task always stays), so `tasks/get` for an older one returns task not found; opt out with `task_store=` on `to_a2a` or `serve_agent` (the CLI has none) |
| AgentCard serving | `A2AStarletteApplication` at `/.well-known/agent-card.json` |
| Push notifications (opt-in; URL checks are ours, in the config store) | `PushNotificationSender` |
| Task resubscription | `DefaultRequestHandler.on_resubscribe` |

## Directory Structure

```
a2a_adapter/
├── __init__.py          # Public API + lazy imports
├── base_adapter.py      # BaseA2AAdapter + AdapterMetadata
├── executor.py          # AdapterAgentExecutor (bridge)
├── cli.py               # Thin console entry point for CLI-backed agents
├── server.py            # to_a2a() / serve_agent() / build_agent_card()
├── loader.py            # load_adapter() / register_adapter()
├── adapter.py           # [deprecated] v0.1 BaseAgentAdapter
├── client.py            # [deprecated] v0.1 server helpers
├── _image_input.py      # Inline image checks and the shared attachment helpers
├── _file_input.py       # Private storage and prompt for files (text; for Antigravity also images and PDFs, for headless DeepSeek Harness and OpenClaw also images) (Claude Code, Codex, Antigravity, DeepSeek Harness (SDK and headless), Pi, omp, OpenClaw, Hermes)
├── _file_output.py      # Per-turn outbox for files sent back to the client
└── integrations/
    ├── __init__.py      # Lazy exports for all adapters
    ├── n8n.py           # N8nAdapter (v0.2) + N8nAgentAdapter (v0.1)
    ├── callable.py      # CallableAdapter + CallableAgentAdapter
    ├── langchain.py     # LangChainAdapter + LangChainAgentAdapter
    ├── langgraph.py     # LangGraphAdapter + LangGraphAgentAdapter
    ├── crewai.py        # CrewAIAdapter + CrewAIAgentAdapter
    ├── ollama.py        # OllamaClient + OllamaAdapter
    ├── claude_code.py   # ClaudeCodeAdapter
    ├── codex.py         # CodexAdapter
    ├── antigravity.py   # AntigravityAdapter (Antigravity CLI, agy)
    ├── openclaw.py      # OpenClawAdapter + OpenClawAgentAdapter
    ├── hermes.py        # HermesAdapter (Hermes Agent gateway pattern)
    ├── deepseek_harness.py  # DeepSeekHarnessAdapter (DeepSeek Harness SDK runtime)
    ├── deepseek_harness_headless.py  # DeepSeekHarnessHeadlessAdapter (stateless dsh CLI)
    ├── _rpc_pool.py     # RpcPoolAdapter: the conversations of Pi and omp, their processes and limits
    ├── omp.py           # OmpAdapter (oh-my-pi) and its persistent JSONL RPC runtime
    └── pi.py            # PiAdapter and internal persistent JSONL RPC runtime
```

## Testing Strategy

- **Unit tests** (`tests/unit/test_v02_*.py`) — test each v0.2 adapter in isolation with mocks
- **Unit tests** (`tests/unit/test_*.py`) — existing v0.1 tests (still passing for backwards compat)
- **CLI tests** (`tests/unit/test_cli.py`) — parsing, help, adapter construction,
  native argument placement, and managed-option rejection
- **Integration tests** (`tests/integration/`) — in-process ASGI requests, including
  shared adapter contracts for Callable, LangChain, LangGraph, CrewAI and Hermes.
- **Offline E2E** (`python -m tests.e2e.runtime`) — real loopback A2A servers
  against fake CLIs, a local DeepSeek SDK double, fake Hermes modules and local HTTP backends.
  `tests/e2e/contracts.py` checks the same public A2A responses over both transports.
- **Image loopback** (`uv run --extra images python -m tests.image_runtime`)
  checks Antigravity, Claude, Codex, Pi, omp, dsh, OpenClaw and Hermes separately from the core-only scenarios.
- **Live compatibility** (`.claude/skills/verify-live/`) — manual checks against
  installed CLIs, never part of pytest or CI.

## Migration Path

- **v0.1 → v0.2**: All v0.1 classes/functions still work with deprecation warnings
- **v0.2 → v0.3**: v0.1 deprecated code will be removed
- The v0.1 adapter classes (`*AgentAdapter`) coexist in each integration file alongside v0.2 classes
