"""LiveKit integration package.

Owns the token minting and the `LiveKitRoomManager` (cached per-session
`SessionBridge` instances). The session bridge itself lives under
`src.transcription.room_bridge` because it is tightly coupled to the
STT pipeline.
"""
