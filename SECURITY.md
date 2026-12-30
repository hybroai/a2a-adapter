# Security Policy

HYBRO AI takes the security of `a2a-adapter` seriously. We appreciate private,
responsible reports from researchers and users.

## Supported Versions

Security updates are provided for the latest release on the `main` branch.

| Version | Supported |
|---|---|
| `main` (latest release) | Yes |
| Earlier releases | No |

## Reporting a Vulnerability

Please do not report security vulnerabilities in public GitHub issues or pull
requests.

Instead, report suspected vulnerabilities privately by email:

- **Email:** [security@hybro.ai](mailto:security@hybro.ai)

Please include as much of the following as you can:

- The affected `a2a-adapter` version or commit (and `a2a-sdk` version, if relevant).
- The adapter or server feature involved.
- Steps to reproduce or a minimal proof of concept.
- Potential impact and any suggested mitigation.

## Scope Notes

`a2a-adapter` is a single-tenant wrapper around an underlying agent. Its
optional `auth_token` (`--auth-token` / `A2A_AUTH_TOKEN`) is a single shared
secret for one trust boundary, not a multi-user authentication system; callers
who share access to a server share one task namespace, one `contextId` session
namespace, and the underlying agent's workspace and credentials. See
[docs/server.md](docs/server.md#bind-address-and-auth) for details.

## Response Process

1. **Acknowledgement:** We aim to acknowledge receipt within 48 hours.
2. **Assessment:** We evaluate the report, confirm scope and severity, and
   follow up with our assessment.
3. **Fix and disclosure:** For confirmed vulnerabilities, we develop and release
   a fix and coordinate disclosure with the reporter.
