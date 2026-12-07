from pathlib import Path
import array, hashlib, math, random, subprocess, sys, tempfile, wave
root=Path(__file__).resolve().parent
out=root/"test-output"
out.mkdir(exist_ok=True)
out=Path(tempfile.mkdtemp(prefix="run-",dir=out))
print(out, flush=True)
rate=16000
rng=random.Random(123)
left=array.array("h")
right=array.array("h")
for i in range(rate*3):
    for data,hz in ((left,440),(right,880)):
        tone=0 if i<rate else 8000*math.sin(2*math.pi*hz*i/rate)
        data.append(round(tone+rng.uniform(-900,900)))
source=out/"fixture.wav"
with wave.open(str(source),"wb") as f:
    f.setparams((2,2,rate,0,"NONE",""))
    f.writeframes(array.array("h",(x for pair in zip(left,right) for x in pair)).tobytes())
digest=hashlib.sha256(source.read_bytes()).digest()
def run(*args):
    subprocess.run([sys.executable,str(root/"audio.py"),*map(str,args)],check=True)
def read(path,channels):
    with wave.open(str(path),"rb") as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(channels,2,rate,len(left))
        return array.array("h",f.readframes(f.getnframes()))
run("split",source,out/"split")
assert read(out/"split/L.wav",1)==left and read(out/"split/R.wav",1)==right
run("spectrum",source,out/"spectrum")
for name in ("L","R"):
    assert (out/f"spectrum/{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
assert (out/"spectrum/L.png").read_bytes()!=(out/"spectrum/R.png").read_bytes()
run("denoise",source,out/"clean.wav","--profile-start",0.1,"--profile-end",0.8)
result=read(out/"clean.wav",2)
def rms(xs):
    return math.sqrt(sum(x*x for x in xs)/len(xs))
for c,(original,hz) in enumerate(((left,440),(right,880))):
    clean=result[c::2]
    region=slice(rate//3,rate*2//3)
    reduction=20*math.log10(rms(original[region])/max(1,rms(clean[region])))
    region=range(rate*2,rate*3-2000)
    sine=[math.sin(2*math.pi*hz*i/rate) for i in region]
    def projection(data):
        return sum(data[i]*x for i,x in zip(region,sine))*2/len(sine)
    ratio=projection(clean)/projection(original)
    print(f"{c}: noise reduction {reduction:.2f} dB, aligned tone ratio {ratio:.3f}")
    assert reduction>=3 and 0.9<=ratio<=1.1
assert hashlib.sha256(source.read_bytes()).digest()==digest
print("PASS: channel samples, spectral PNGs, denoise and source preservation")


run("spectrum",out/"split/L.wav",out/"mono")
assert (out/"mono/mono.png").is_file()
for args in (
    ("split", out/"split/L.wav", out/"invalid-split"),
    ("denoise", source, out/"invalid.wav", "--profile-start", 0, "--profile-end", 0.001),
    ("denoise", source, source, "--profile-start", 0.1, "--profile-end", 0.8),
):
    attempt=subprocess.run([sys.executable,str(root/"audio.py"),*map(str,args)],capture_output=True)
    assert attempt.returncode == 1
assert hashlib.sha256(source.read_bytes()).digest()==digest
print("PASS: mono spectrum and invalid inputs rejected")
