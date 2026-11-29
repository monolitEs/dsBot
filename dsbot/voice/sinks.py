from discord import sinks
import io
import threading
import time


class StreamSink(sinks.WaveSink):
    # Pycord 2.8's reader expects the sink event/tree protocol even for a leaf.
    __sink_listeners__ = ()
    MAX_PARTICIPANTS = 32
    MAX_PCM_BYTES = 2 * 48000 * 2 * 2
    OVERFLOW_LOG_INTERVAL = 5

    def __init__(self, *, channel_id=None, filters=None):
        super().__init__(filters=filters)
        self.channel_id = channel_id
        self.close_callback = None
        self._buffer_lock = threading.Lock()
        self._listening = True
        self._gaps = set()
        self._next_overflow_log = 0
        self._participant_limit_logged = False

    def is_opus(self):
        return False  # Ask PacketDecoder for PCM, preserving the existing STT input.

    def walk_children(self):
        return iter(())

    def write(self, data, user):
        if user is not None:
            self._write_pcm(data.pcm, user.id)

    @sinks.Filters.container
    def _write_pcm(self, data, user):
        with self._buffer_lock:
            if self.finished or not self._listening:
                return
            if user not in self.audio_data:
                if len(self.audio_data) >= self.MAX_PARTICIPANTS:
                    if not self._participant_limit_logged:
                        print(f'Voice WARNING: participant_limit channel={self.channel_id} '
                              f'user={user} limit={self.MAX_PARTICIPANTS}')
                        self._participant_limit_logged = True
                    return
                self.audio_data[user] = sinks.AudioData(io.BytesIO())
                print(f'Voice INFO: first_pcm channel={self.channel_id} user={user}')
            audio = self.audio_data[user]
            if audio.file.tell() + len(data) > self.MAX_PCM_BYTES:
                audio.file.seek(0)
                audio.file.truncate(0)
                self._gaps.add(user)
                now = time.monotonic()
                if now >= self._next_overflow_log:
                    print(f'Voice WARNING: pcm_overflow channel={self.channel_id} '
                          f'user={user} action=reset_partial_phrase')
                    self._next_overflow_log = now + self.OVERFLOW_LOG_INTERVAL
                return
            audio.write(data)

    def set_listening(self, enabled: bool):
        """Discard queued PCM at both boundaries of a playback interval."""
        with self._buffer_lock:
            self._listening = enabled
            self._gaps.clear()
            for audio in self.audio_data.values():
                audio.file.seek(0)
                audio.file.truncate(0)

    def read(self, user_id) -> bytes:
        """Consume this participant's pending PCM without retaining its history."""
        data, _gap = self.drain(user_id)
        return data

    def drain(self, user_id) -> tuple[bytes, bool]:
        """Consume PCM and its discontinuity marker under the same lock."""
        with self._buffer_lock:
            audio = self.audio_data.get(user_id)
            if audio is None:
                raise KeyError("User not found")
            data = audio.file.getvalue()
            audio.file.seek(0)
            audio.file.truncate(0)
            gap = user_id in self._gaps
            self._gaps.discard(user_id)
            return data, gap

    def cleanup(self):
        # Streaming consumers own the drained PCM; no final WAV is needed.
        with self._buffer_lock:
            self.finished = True
            for audio in self.audio_data.values():
                audio.file.close()
            self.audio_data.clear()
            self._gaps.clear()
            callback, self.close_callback = self.close_callback, None
        if callback is not None:
            callback()
