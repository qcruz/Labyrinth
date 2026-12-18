"""One second of mono sound as eight time slices of eight spectral levels."""
from io import BytesIO
import wave
import numpy as np

RATE = 8000
SLICE = RATE // 8
EDGES = np.array([64, 192, 320, 480, 720, 1040, 1520, 2240, 3600])
CENTERS = (EDGES[1:] + EDGES[:-1]) / 2
MAX_WAV = 2 * 1024 * 1024


def encode(source):
    """Convert PCM WAV to time-major energy bytes, or validate an encoded frame."""
    if isinstance(source, list):
        if len(source) != 64 or any(type(v) is not int or not 0 <= v <= 255 for v in source):
            raise ValueError("Expected 64 audio bytes")
        return bytes(source)
    if not isinstance(source, bytes) or not 0 < len(source) <= MAX_WAV:
        raise ValueError("Expected PCM WAV bytes, up to 2 MiB")
    try:
        with wave.open(BytesIO(source), "rb") as w:
            channels, width, rate, count = w.getparams()[:4]
            if channels not in (1,2) or width not in (1,2) or not 8000 <= rate <= 96000 or count < 1:
                raise ValueError("Use 8/16-bit mono or stereo PCM at 8–96 kHz")
            count = min(count,rate)
            raw = w.readframes(count)
            if len(raw) != count * width * channels:
                raise ValueError("Truncated WAV")
    except (EOFError, wave.Error) as exc:
        raise ValueError("Invalid PCM WAV") from exc
    samples = (np.frombuffer(raw, '<i2') / 32768 if width == 2 else
               (np.frombuffer(raw, 'u1').astype(float)-128)/128)
    mono = samples.reshape(-1,channels).mean(axis=1)
    # Analyze at source rate to avoid aliasing high frequencies onto lower bands.
    padded = np.pad(mono,(0, rate-count))
    frames = []
    for frame in np.array_split(padded,8):
        window = np.hanning(len(frame))
        power = abs(np.fft.rfft(frame * window))**2
        freq = np.fft.rfftfreq(len(frame),1/rate)
        energy = np.histogram(freq, bins=EDGES, weights=power)[0]
        amp = np.sqrt(np.maximum(0, 2*energy/(len(frame)*(window@window))))
        frames.extend(np.rint(255*np.clip(amp,0,1)).astype('u1'))
    return bytes(frames)


def stream_bytes(levels):
    """Tag each slice with its time index so repeated tones retain their order."""
    if len(levels) != 64:
        raise ValueError("Expected eight slices")
    return bytes(((i // 8) << 5) | (level >> 3) for i,level in enumerate(levels))


def wav(samples):
    pcm = np.rint(np.clip(samples,-1,1)*32767).astype('<i2')
    out = BytesIO()
    with wave.open(out,'wb') as stream:
        stream.setparams((1,2,RATE,len(pcm),'NONE','not compressed'))
        stream.writeframes(pcm.tobytes())
    return out.getvalue()


def generate(tokens):
    """Synthesize a bounded WAV from draft bytes. Never play audio automatically."""
    from src.world_model.shutter import raw_bytes
    data = bytearray()
    for token in tokens:
        try:
            chunk = raw_bytes(token)
        except ValueError:
            chunk = token.encode('utf8',errors='replace')
        data.extend(chunk[:64-len(data)])
        if len(data)==64:
            break
    if not data:
        raise ValueError("Empty audio draft")
    levels = np.frombuffer(bytes(data).ljust(64,b'\0'),'u1').reshape(8,8)/255
    waves = np.sin(2*np.pi*CENTERS[:,None]*np.arange(SLICE)/RATE)
    samples = levels @ waves
    ramp = np.linspace(0,1,40)
    samples[:,:40] *= ramp
    samples[:,-40:] *= ramp[::-1]
    return wav(.25*samples.ravel()/max(1.,np.max(np.abs(samples))))
