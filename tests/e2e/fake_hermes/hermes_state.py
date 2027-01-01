class SessionDB:
    def __init__(self):
        self._messages = {}

    def append(self, session_id, content):
        self._messages.setdefault(session_id, []).append({"role": "user", "content": content})

    def get_messages_as_conversation(self, session_id):
        return list(self._messages.get(session_id, []))
