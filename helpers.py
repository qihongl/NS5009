import base64
import io
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def load_wav(path):
    sr, pcm = wavfile.read(path)
    raw = pcm.astype(np.float32) / 32768.0
    norm = (raw - raw.mean()) / (raw.std() + 1e-8) * 0.08
    return sr, raw, norm


def plot_audio_pair(fe, norm_h, norm_c, colors):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 5.2), sharex="col")
    for i, (title, w, col) in enumerate([
        ("Healthy control", norm_h, colors[0]),
        ("COVID-positive patient", norm_c, colors[1]),
    ]):
        t = np.arange(len(w)) / 16000.0
        axes[0, i].plot(t, w, color=col, linewidth=0.7)
        axes[0, i].set(ylim=(-0.45, 0.45), xlim=(0, t[-1]), title=title)
        mel = fe(w, sampling_rate=16000, return_tensors="pt").input_features[0].numpy()
        n_mel = min(mel.shape[1], int(round(t[-1] * 100)))
        axes[1, i].imshow(mel[:, :n_mel], origin="lower", aspect="auto", extent=[0, t[-1], 0, 80], cmap="magma")
        axes[1, i].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[1, 0].set_ylabel("Mel bin")
    fig.tight_layout()
    plt.show()


def plot_live_result(fe, wav_norm, Z, y, z_my, score, tag, colors):
    pred = "COVID-positive" if score > 0 else "Healthy"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    t = np.arange(len(wav_norm)) / 16000.0
    mel = fe(wav_norm, sampling_rate=16000, return_tensors="pt").input_features[0].numpy()
    n_mel = min(mel.shape[1], int(round(t[-1] * 100)))
    ax1.imshow(mel[:, :n_mel], origin="lower", aspect="auto", extent=[0, t[-1], 0, 80], cmap="magma")
    ax1.set(xlabel="Time (s)", ylabel="Mel bin", title=f"{tag} spectrogram")
    for cls, lbl, col in [(0, "Healthy", colors[0]), (1, "COVID-positive", colors[1])]:
        m = y == cls
        ax2.scatter(Z[m, 0], Z[m, 1], color=col, alpha=0.45, s=40, edgecolors="none", label=lbl)
    ax2.scatter(z_my[0], z_my[1], color="gold", marker="*", s=320, edgecolors="black", linewidths=1.3, label=tag, zorder=6)
    ax2.set(xlabel="PC 1", ylabel="PC 2", title=f"SVM score = {score:+.2f} ({pred})")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.tight_layout()
    plt.show()


def record_voice_colab(seconds=5):
    from google.colab import output
    from IPython.display import HTML, display

    js = f"""
    new Promise(async (resolve, reject) => {{
      try {{
        const stream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
        const ctx = new (window.AudioContext || window.webkitAudioContext)({{ sampleRate: 16000 }});
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(4096, 1, 1);
        const chunks = [];
        proc.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        src.connect(proc);
        proc.connect(ctx.destination);
        await new Promise((r) => setTimeout(r, {int(seconds * 1000)}));
        proc.disconnect();
        src.disconnect();
        stream.getTracks().forEach((t) => t.stop());
        const sr = ctx.sampleRate;
        await ctx.close();
        const total = chunks.reduce((a, b) => a + b.length, 0);
        const buf = new Float32Array(total);
        let off = 0;
        for (const c of chunks) {{ buf.set(c, off); off += c.length; }}
        const ab = new ArrayBuffer(44 + total * 2);
        const v = new DataView(ab);
        const wStr = (p, s) => {{ for (let i = 0; i < s.length; i++) v.setUint8(p + i, s.charCodeAt(i)); }};
        wStr(0, "RIFF"); v.setUint32(4, 36 + total * 2, true); wStr(8, "WAVE");
        wStr(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
        v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
        v.setUint16(32, 2, true); v.setUint16(34, 16, true); wStr(36, "data");
        v.setUint32(40, total * 2, true);
        for (let i = 0; i < total; i++) {{
          const s = Math.max(-1, Math.min(1, buf[i]));
          v.setInt16(44 + i * 2, s < 0 ? s * 32768 : s * 32767, true);
        }}
        const bytes = new Uint8Array(ab);
        let bin = "";
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        resolve(btoa(bin));
      }} catch (err) {{
        reject(String(err));
      }}
    }})
    """
    display(HTML(f"<b>Recording for {seconds} seconds—count from 1 to 10 now...</b>"))
    b64 = output.eval_js(js, timeout_sec=seconds + 20)
    sr, pcm = wavfile.read(io.BytesIO(base64.b64decode(b64)))
    raw = pcm.astype(np.float32) / 32768.0
    if sr != 16000:
        raw = resample_poly(raw, 16000, sr).astype(np.float32)
    norm = (raw - raw.mean()) / (raw.std() + 1e-8) * 0.08
    return 16000, raw, norm
