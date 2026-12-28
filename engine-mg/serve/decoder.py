"""In-memory, visual-only Glimmer video sampler. Isolated child per upload."""
import io, json, math, pathlib, resource, struct, sys
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (75, 80))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().with_name("deps")))
import av
from PIL import Image
av.logging.set_level(av.logging.PANIC)

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def indices(last, n):
    step = f32(last/(n-1))
    return [int(f32(i*step if i<n//2 else last-(n-1-i)*step)) for i in range(n)]

def no_external(*args):
    raise ValueError("external references disabled")

def sample(data):
    # Force self-contained demuxers. No playlists, URLs, file paths or sound.
    fmt = 'mov' if data[4:8] == b'ftyp' else 'matroska' if data[:4] == bytes.fromhex('1a45dfa3') else None
    if not fmt:
        raise ValueError("expected MP4, MOV or WebM")
    def open_clip():
        return av.open(io.BytesIO(data), format=fmt, io_open=no_external,
                       options={"protocol_whitelist":"pipe", "enable_drefs":"0",
                                "use_absolute_path":"0","max_pixels":"2304000"})
    with open_clip() as clip:
        v = clip.streams.video[0]
        if v.codec_context.name not in ("h264","hevc","vp8","vp9","av1","mpeg4"):
            raise ValueError("unsupported codec")
        w,h = v.codec_context.width,v.codec_context.height
        if min(w,h)<16 or max(w,h)>4096 or max(w,h)>12*min(w,h) or w*h>2304000:
            raise ValueError("resolution")
        v.codec_context.thread_count=2
        times=[]
        for f in clip.decode(v):
            if f.width!=w or f.height!=h or len(times)>=7200 or f.time is None or f.is_corrupt:
                raise ValueError("invalid or excessive frames")
            times.append(float(f.time))
        if not times or any(b<a for a,b in zip(times,times[1:])):
            raise ValueError("missing timestamps")
        rate=float(v.average_rate or v.guessed_rate or 0)
        if rate<=0:
            raise ValueError("missing frame rate")
        duration=times[-1]-times[0]+1/rate
        if duration>120.001 or duration<=0:
            raise ValueError("duration")
        n=max(2,min(48,len(times),int(duration*2+1e-6))//2*2)
        pick=indices(len(times)-1,n)
    with open_clip() as clip:
        v=clip.streams.video[0]
        v.codec_context.thread_count=2
        j=0
        for i,f in enumerate(clip.decode(v)):
            if i!=pick[j]:
                continue
            im=f.to_image()
            rot=f.rotation
            if rot in (90,180,270,-90,-180,-270):
                im=im.rotate(rot,expand=True)
            elif rot:
                raise ValueError("rotation")
            while j<n and i==pick[j]:
                if j%2==0:
                    wh=im.size
                    first=im.tobytes()
                else:
                    if im.size!=wh:
                        raise ValueError("changing resolution")
                    with open(str(j//2)+'.pair','xb') as out:
                        out.write(struct.pack('<II',*wh))
                        out.write(first)
                        out.write(im.tobytes())
                j+=1
            if j==n:
                break
        if j!=n:
            raise ValueError("short read")
    return [round(times[k]-times[0],6) for k in pick]

if __name__=='__main__':
    print(json.dumps(sample(sys.stdin.buffer.read(64*1024*1024+1)), allow_nan=False))
