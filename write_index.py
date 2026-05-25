from pathlib import Path

Path("app/static").mkdir(parents=True, exist_ok=True)

html = open("app/static/index.html", "w", encoding="utf-8")
html.write("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DeepShield AI</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600;700&family=Share+Tech+Mono&display=swap');
:root{--bg:#020408;--surface:#060d18;--panel:#0a1628;--border:rgba(0,200,255,.12);--glow:#00c8ff;--glow2:#7b2fff;--glow3:#ff2f7b;--text:#e8f4ff;--muted:rgba(232,244,255,.45);--real:#00ff9d;--fake:#ff3a6e;--mono:'Share Tech Mono',monospace;--head:'Orbitron',sans-serif;--body:'Rajdhani',sans-serif}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);font-family:var(--body);font-size:16px;min-height:100vh;overflow-x:hidden}
#bg-canvas{position:fixed;inset:0;z-index:0;pointer-events:none}
body::before{content:'';position:fixed;inset:0;z-index:1;background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,200,255,.012) 2px,rgba(0,200,255,.012) 4px);pointer-events:none;animation:scanMove 8s linear infinite}
@keyframes scanMove{from{background-position:0 0}to{background-position:0 200px}}
#app{position:relative;z-index:2}
nav{display:flex;align-items:center;justify-content:space-between;padding:1rem 2.5rem;border-bottom:1px solid var(--border);background:rgba(2,4,8,.8);backdrop-filter:blur(20px);position:sticky;top:0;z-index:100}
.nav-title{font-family:var(--head);font-size:1rem;font-weight:900;letter-spacing:3px;background:linear-gradient(135deg,var(--glow),var(--glow2));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.nav-sub{font-family:var(--mono);font-size:.55rem;color:var(--muted);letter-spacing:2px;margin-top:1px}
.nav-status{display:flex;align-items:center;gap:8px;font-family:var(--mono);font-size:.65rem;color:var(--real)}
.dot{width:6px;height:6px;border-radius:50%;background:var(--real);box-shadow:0 0 6px var(--real);animation:blink 2s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
.sys-info{display:flex;gap:1.5rem}
.sys-chip{font-family:var(--mono);font-size:.55rem;color:var(--muted);letter-spacing:1px;padding:3px 10px;border:1px solid rgba(255,255,255,.08);border-radius:2px}
.sys-chip span{color:var(--glow)}
.hero{padding:4rem 2.5rem 2rem;text-align:center}
.hero-eye{font-family:var(--mono);font-size:.65rem;color:var(--glow);letter-spacing:4px;margin-bottom:1.2rem;opacity:0;animation:fadeUp .8s .2s ease forwards}
.hero-h1{font-family:var(--head);font-size:clamp(2.2rem,5vw,4.5rem);font-weight:900;letter-spacing:4px;line-height:1;margin-bottom:.5rem;opacity:0;animation:fadeUp .8s .4s ease forwards}
.grad-txt{background:linear-gradient(135deg,#fff,var(--glow) 60%,var(--glow2));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{font-size:1rem;color:var(--muted);max-width:580px;margin:1rem auto;line-height:1.7;font-weight:300;opacity:0;animation:fadeUp .8s .6s ease forwards}
.badges{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:1.5rem;opacity:0;animation:fadeUp .8s .8s ease forwards}
.badge{font-family:var(--mono);font-size:.6rem;padding:4px 12px;border-radius:2px;letter-spacing:2px;border:1px solid;background:rgba(0,0,0,.3)}
.b-blue{border-color:var(--glow);color:var(--glow)}
.b-purple{border-color:var(--glow2);color:var(--glow2)}
.b-pink{border-color:var(--glow3);color:var(--glow3)}
.b-green{border-color:var(--real);color:var(--real)}
@keyframes fadeUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--border);border:1px solid var(--border);margin:1.5rem 2.5rem}
.stat{background:var(--surface);padding:1.2rem 1.5rem;text-align:center;transition:background .3s;position:relative;overflow:hidden}
.stat:hover{background:rgba(0,200,255,.04)}
.stat::after{content:'';position:absolute;bottom:0;left:0;right:0;height:2px;background:var(--glow);transform:scaleX(0);transition:transform .3s}
.stat:hover::after{transform:scaleX(1)}
.snum{font-family:var(--head);font-size:1.8rem;font-weight:900;background:linear-gradient(135deg,var(--glow),var(--glow2));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.slbl{font-family:var(--mono);font-size:.55rem;color:var(--muted);letter-spacing:2px;text-transform:uppercase;margin-top:3px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--border);margin:0 2.5rem;border:1px solid var(--border)}
.panel{background:var(--surface);position:relative;overflow:hidden}
.panel::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--glow),transparent)}
.ph{display:flex;align-items:center;justify-content:space-between;padding:.8rem 1.2rem;border-bottom:1px solid var(--border);background:rgba(0,200,255,.02)}
.pt{font-family:var(--mono);font-size:.6rem;color:var(--glow);letter-spacing:3px;display:flex;align-items:center;gap:7px}
.pt-dot{width:5px;height:5px;border-radius:50%;background:var(--glow);box-shadow:0 0 4px var(--glow)}
.pid{font-family:var(--mono);font-size:.5rem;color:rgba(255,255,255,.15);letter-spacing:1px}
.pb{padding:1.2rem}
.upzone{border:1px dashed rgba(0,200,255,.2);border-radius:4px;padding:2rem 1rem;text-align:center;cursor:pointer;transition:all .3s;position:relative;overflow:hidden;background:rgba(0,200,255,.02)}
.upzone:hover{border-color:var(--glow);background:rgba(0,200,255,.05);box-shadow:0 0 20px rgba(0,200,255,.06) inset}
.upzone input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.up-icon{font-size:1.8rem;display:block;margin-bottom:.6rem}
.up-lbl{font-family:var(--mono);font-size:.65rem;color:var(--glow);letter-spacing:2px;display:block;margin-bottom:.3rem}
.up-sub{font-size:.72rem;color:var(--muted)}
.preview-wrap{position:relative;background:#000;border:1px solid var(--border);border-radius:4px;overflow:hidden;margin-top:.8rem;display:none}
.preview-wrap img,.preview-wrap video{width:100%;display:block;max-height:200px;object-fit:cover}
.corners{position:absolute;inset:0;pointer-events:none}
.corner{position:absolute;width:12px;height:12px;border-color:var(--glow);border-style:solid}
.c-tl{top:0;left:0;border-width:2px 0 0 2px}
.c-tr{top:0;right:0;border-width:2px 2px 0 0}
.c-bl{bottom:0;left:0;border-width:0 0 2px 2px}
.c-br{bottom:0;right:0;border-width:0 2px 2px 0}
.scan-line{position:absolute;top:-100%;left:0;width:100%;height:3px;background:linear-gradient(90deg,transparent,var(--glow),transparent);animation:none}
.preview-wrap.scanning .scan-line{animation:scan 1.5s ease-in-out infinite}
@keyframes scan{to{top:110%}}
.abtn{width:100%;padding:.75rem;background:transparent;border:1px solid;font-family:var(--mono);font-size:.65rem;letter-spacing:3px;text-transform:uppercase;cursor:pointer;position:relative;overflow:hidden;transition:all .3s;margin-top:.8rem}
.abtn::before{content:'';position:absolute;inset:0;transform:translateX(-100%);transition:transform .3s;z-index:0}
.abtn:hover::before{transform:translateX(0)}
.abtn span{position:relative;z-index:1}
.abtn:disabled{opacity:.35;cursor:not-allowed}
.abtn-blue{border-color:var(--glow);color:var(--glow)}
.abtn-blue::before{background:var(--glow)}
.abtn-blue:hover{color:var(--bg)}
.abtn-purple{border-color:var(--glow2);color:var(--glow2)}
.abtn-purple::before{background:var(--glow2)}
.abtn-purple:hover{color:#fff}
.abtn-pink{border-color:var(--glow3);color:var(--glow3)}
.abtn-pink::before{background:var(--glow3)}
.abtn-pink:hover{color:#fff}
.load-wrap{display:none;text-align:center;padding:.8rem 0}
.load-wrap.on{display:block}
.hex-spin{width:36px;height:36px;margin:0 auto .6rem;animation:hexSpin 1.2s linear infinite}
@keyframes hexSpin{to{transform:rotate(360deg)}}
.load-txt{font-family:var(--mono);font-size:.58rem;letter-spacing:3px;animation:txtBlink 1s ease-in-out infinite}
@keyframes txtBlink{0%,100%{opacity:1}50%{opacity:.3}}
.result{margin-top:.8rem;padding:1rem;border:1px solid;border-radius:4px;position:relative;overflow:hidden;text-align:center;display:none}
.result.on{display:block}
.result.fake{border-color:rgba(255,58,110,.4);background:rgba(255,58,110,.05)}
.result.real{border-color:rgba(0,255,157,.4);background:rgba(0,255,157,.05)}
.r-scan{position:absolute;top:0;left:-100%;width:100%;height:100%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.04),transparent);animation:rScan 1.2s ease-out}
@keyframes rScan{to{left:100%}}
.r-verdict{font-family:var(--head);font-size:1.2rem;font-weight:900;letter-spacing:3px}
.result.fake .r-verdict{color:var(--fake)}
.result.real .r-verdict{color:var(--real)}
.r-conf{font-family:var(--mono);font-size:.6rem;color:var(--muted);letter-spacing:2px;margin-top:5px}
.cbars{margin-top:.8rem}
.crow{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.clbl{font-family:var(--mono);font-size:.58rem;color:var(--muted);width:36px;text-transform:uppercase}
.ctrack{flex:1;height:3px;background:rgba(255,255,255,.06);border-radius:2px;overflow:hidden}
.cfill{height:100%;border-radius:2px;transition:width 1s cubic-bezier(.4,0,.2,1);width:0}
.cfill.real{background:linear-gradient(90deg,var(--real),#00ffcc)}
.cfill.fake{background:linear-gradient(90deg,var(--fake),#ff7b9c)}
.cpct{font-family:var(--mono);font-size:.58rem;width:34px;text-align:right}
.cpct.real{color:var(--real)}
.cpct.fake{color:var(--fake)}
.reason-box{margin-top:.8rem;padding:1rem;border:1px solid;border-radius:4px;display:none;text-align:left}
.reason-box.on{display:block}
.reason-box.fake{border-color:rgba(255,58,110,.25);background:rgba(255,58,110,.04)}
.reason-box.real{border-color:rgba(0,255,157,.25);background:rgba(0,255,157,.04)}
.reason-title{font-family:var(--mono);font-size:.6rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:.6rem;font-weight:700}
.reason-box.fake .reason-title{color:var(--fake)}
.reason-box.real .reason-title{color:var(--real)}
.reason-primary{font-size:.82rem;color:var(--text);margin-bottom:.6rem;line-height:1.5}
.evidence-list{list-style:none;margin:0;padding:0}
.evidence-list li{font-family:var(--mono);font-size:.58rem;color:var(--muted);padding:4px 0;border-top:1px solid rgba(255,255,255,.04);line-height:1.5}
.evidence-list li::before{content:"► ";color:var(--glow);margin-right:4px}
.artifact-chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:.6rem}
.achip{font-family:var(--mono);font-size:.5rem;padding:2px 8px;border-radius:2px;letter-spacing:1px}
.achip.fake{border:1px solid rgba(255,58,110,.4);color:var(--fake)}
.achip.real{border:1px solid rgba(0,255,157,.4);color:var(--real)}
.conf-explain{font-family:var(--mono);font-size:.55rem;color:var(--muted);margin-top:.6rem;padding-top:.5rem;border-top:1px solid rgba(255,255,255,.06)}
.remove-btn{display:none;width:100%;margin-top:.6rem;padding:.55rem;background:transparent;border:1px solid rgba(255,255,255,.1);color:rgba(255,255,255,.35);font-family:var(--mono);font-size:.58rem;letter-spacing:2px;cursor:pointer;border-radius:3px;transition:all .3s;text-transform:uppercase}
.remove-btn:hover{border-color:var(--fake);color:var(--fake);background:rgba(255,58,110,.05)}
.remove-btn.on{display:block}
.gcam{margin-top:1rem;display:none}
.sec-lbl{font-family:var(--mono);font-size:.58rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:.5rem}
.gcam-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
.gcell{border:1px solid var(--border);border-radius:3px;overflow:hidden;position:relative}
.gcell img{width:100%;display:block}
.gcell-lbl{position:absolute;bottom:0;left:0;right:0;font-family:var(--mono);font-size:.45rem;color:var(--glow);padding:2px 5px;background:rgba(0,0,0,.7);letter-spacing:1px}
.fgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:3px;margin-top:.8rem}
.fitem{position:relative;border:1px solid var(--border);border-radius:2px;overflow:hidden;aspect-ratio:1;background:var(--panel)}
.fitem img{width:100%;height:100%;object-fit:cover}
.ftag{position:absolute;top:2px;right:2px;font-family:var(--mono);font-size:.45rem;padding:1px 4px;border-radius:1px;font-weight:700;letter-spacing:1px}
.ftag.f{background:var(--fake);color:#fff}
.ftag.r{background:var(--real);color:#000}
.spec-img{width:100%;border:1px solid var(--border);border-radius:4px;margin-top:.8rem;display:none}
.arch{background:var(--surface);border:1px solid var(--border);border-top:none;margin:0 2.5rem;position:relative}
.arch::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--glow2),transparent)}
.arch-inner{padding:1.8rem 2.2rem}
.arch-ttl{font-family:var(--mono);font-size:.58rem;color:var(--glow2);letter-spacing:3px;text-transform:uppercase;margin-bottom:1.5rem;display:flex;align-items:center;gap:10px}
.arch-ttl::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,var(--border),transparent)}
.pipeline{display:flex;align-items:center;overflow-x:auto;padding-bottom:.8rem}
.pnode{flex-shrink:0;width:110px;text-align:center}
.pbox{border:1px solid;padding:10px 6px;border-radius:4px;transition:all .3s;cursor:default}
.pbox:hover{transform:translateY(-3px);box-shadow:0 6px 20px rgba(0,0,0,.4)}
.p-icon{font-size:1.2rem;display:block;margin-bottom:4px}
.p-name{font-family:var(--mono);font-size:.52rem;letter-spacing:1px;text-transform:uppercase;display:block}
.p-sub{font-family:var(--mono);font-size:.45rem;color:var(--muted);margin-top:2px;display:block}
.pb-blue{border-color:rgba(0,200,255,.4);color:var(--glow)}
.pb-purple{border-color:rgba(123,47,255,.4);color:var(--glow2)}
.pb-pink{border-color:rgba(255,47,123,.4);color:var(--glow3)}
.pb-green{border-color:rgba(0,255,157,.4);color:var(--real)}
.pb-white{border-color:rgba(255,255,255,.12);color:rgba(255,255,255,.6)}
.parr{flex-shrink:0;width:26px;display:flex;align-items:center;justify-content:center;color:rgba(0,200,255,.25);font-size:.9rem}
.mcards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:1.5rem}
.mcard{background:linear-gradient(135deg,rgba(0,200,255,.03),rgba(123,47,255,.03));border:1px solid var(--border);border-radius:6px;padding:1.1rem;transition:all .3s;position:relative}
.mcard:hover{border-color:rgba(0,200,255,.3);box-shadow:0 0 24px rgba(0,200,255,.07);transform:translateY(-4px)}
.mc-ic{font-size:1.4rem;margin-bottom:.5rem}
.mc-nm{font-family:var(--head);font-size:.65rem;letter-spacing:2px;margin-bottom:.4rem}
.mc-acc{font-family:var(--head);font-size:1.4rem;font-weight:900;background:linear-gradient(135deg,var(--glow),var(--real));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.mc-rows{margin-top:.6rem}
.mc-row{display:flex;justify-content:space-between;padding:3px 0;border-top:1px solid rgba(255,255,255,.04);font-size:.68rem}
.mck{color:var(--muted)}
.mcv{color:var(--text);font-weight:500}
footer{margin:1.5rem 2.5rem 0;padding:1.2rem 0;border-top:1px solid var(--border);display:flex;justify-content:space-between;align-items:center}
.ft{font-family:var(--mono);font-size:.55rem;color:var(--muted);letter-spacing:1px}
.fbs{display:flex;gap:1.2rem}
.fb{font-family:var(--mono);font-size:.5rem;color:var(--glow);opacity:.4;letter-spacing:1px}
::-webkit-scrollbar{width:3px;height:3px}
::-webkit-scrollbar-thumb{background:rgba(0,200,255,.3)}
</style>
</head>
<body>
<canvas id="bg-canvas"></canvas>
<div id="app">
<nav>
  <div style="display:flex;align-items:center;gap:12px">
    <svg width="34" height="34" viewBox="0 0 40 40">
      <defs><linearGradient id="hg" x1="4" y1="2" x2="36" y2="38" gradientUnits="userSpaceOnUse"><stop stop-color="#00c8ff"/><stop offset="1" stop-color="#7b2fff"/></linearGradient></defs>
      <polygon points="20,2 36,11 36,29 20,38 4,29 4,11" stroke="url(#hg)" stroke-width="1.5" fill="rgba(0,200,255,0.06)"/>
      <text x="20" y="25" text-anchor="middle" font-size="11" fill="#00c8ff" font-family="Orbitron" font-weight="900">DS</text>
    </svg>
    <div><div class="nav-title">DEEPSHIELD</div><div class="nav-sub">MULTIMODAL AI DETECTION SYSTEM</div></div>
  </div>
  <div class="sys-info">
    <div class="sys-chip">DEVICE: <span id="nav-device">LOADING</span></div>
    <div class="sys-chip">GPU: <span id="nav-gpu">-</span></div>
    <div class="sys-chip">MODELS: <span id="nav-models">-</span></div>
  </div>
  <div class="nav-status"><div class="dot"></div>SYSTEM ONLINE</div>
</nav>
<section class="hero">
  <div class="hero-eye">// NEURAL DEEPFAKE FORENSICS PLATFORM v2.0</div>
  <h1 class="hero-h1"><span class="grad-txt">DEEPSHIELD AI</span></h1>
  <p class="hero-sub">Military-grade multimodal deepfake detection powered by dual-branch EfficientNet with FFT frequency analysis, temporal video inspection, and Grad-CAM explainability.</p>
  <div class="badges">
    <span class="badge b-blue">EfficientNet-B4</span>
    <span class="badge b-purple">FFT Dual Branch</span>
    <span class="badge b-blue">Grad-CAM XAI</span>
    <span class="badge b-pink">Mel Spectrogram</span>
    <span class="badge b-green">99.70% Accuracy</span>
    <span class="badge b-purple">43.2M Params</span>
    <span class="badge b-blue">FaceForensics++</span>
    <span class="badge b-pink">RTX 4050 GPU</span>
  </div>
</section>
<div class="stats">
  <div class="stat"><div class="snum">99.70%</div><div class="slbl">Image Accuracy</div></div>
  <div class="stat"><div class="snum">140K</div><div class="slbl">Training Images</div></div>
  <div class="stat"><div class="snum">43.2M</div><div class="slbl">Fusion Params</div></div>
  <div class="stat"><div class="snum">3</div><div class="slbl">Modalities</div></div>
</div>
<div class="grid3">
  <div class="panel">
    <div class="ph"><div class="pt"><div class="pt-dot"></div>IMAGE ANALYSIS</div><div class="pid">MOD-01 // EfficientNet-B4 + FFT</div></div>
    <div class="pb">
      <div class="upzone" id="img-zone"><input type="file" accept="image/*" onchange="handleImg(this)"><span class="up-icon">&#128444;</span><span class="up-lbl">DROP IMAGE FILE</span><span class="up-sub">JPG / PNG / WEBP / BMP</span></div>
      <div class="preview-wrap" id="img-pw"><img id="img-prv" src="" alt=""><div class="corners"><div class="corner c-tl"></div><div class="corner c-tr"></div><div class="corner c-bl"></div><div class="corner c-br"></div></div><div class="scan-line"></div></div>
      <button class="abtn abtn-blue" id="img-btn" onclick="runImage()" disabled><span>&#10230; INITIALIZE SCAN</span></button>
      <div class="load-wrap" id="img-load"><svg class="hex-spin" viewBox="0 0 44 44"><polygon points="22,2 40,12 40,32 22,42 4,32 4,12" stroke="#00c8ff" stroke-width="1.5" fill="none" stroke-dasharray="4 2"/></svg><div class="load-txt" style="color:var(--glow)">ANALYZING...</div></div>
      <div class="result" id="img-res"><div class="r-scan"></div><div class="r-verdict" id="img-v"></div><div class="r-conf" id="img-c"></div><div class="cbars"><div class="crow"><span class="clbl">Real</span><div class="ctrack"><div class="cfill real" id="img-rb"></div></div><span class="cpct real" id="img-rp">0%</span></div><div class="crow"><span class="clbl">Fake</span><div class="ctrack"><div class="cfill fake" id="img-fb"></div></div><span class="cpct fake" id="img-fp">0%</span></div></div></div>
      <div class="reason-box" id="img-reason"><div class="reason-title" id="img-rtitle">ANALYSIS REPORT</div><div class="reason-primary" id="img-rprimary"></div><ul class="evidence-list" id="img-evidence"></ul><div class="artifact-chips" id="img-artifacts"></div><div class="conf-explain" id="img-cexplain"></div></div>
      <div class="gcam" id="img-gc"><div class="sec-lbl" style="color:var(--glow2)">GRAD-CAM EXPLAINABILITY</div><div class="gcam-grid"><div class="gcell"><img id="gc-orig" src=""><div class="gcell-lbl">ORIGINAL</div></div><div class="gcell"><img id="gc-heat" src=""><div class="gcell-lbl">ATTENTION MAP</div></div><div class="gcell"><img id="gc-over" src=""><div class="gcell-lbl">OVERLAY</div></div></div><div style="font-size:.68rem;color:var(--muted);margin-top:.5rem;line-height:1.5">Red/yellow = high attention regions where AI detected artifacts</div></div>
      <button class="remove-btn" id="img-remove" onclick="removeFile('img')">&#10005; REMOVE FILE</button>
    </div>
  </div>
  <div class="panel">
    <div class="ph"><div class="pt"><div class="pt-dot" style="background:var(--glow2);box-shadow:0 0 4px var(--glow2)"></div>VIDEO ANALYSIS</div><div class="pid">MOD-02 // Frame CNN Temporal</div></div>
    <div class="pb">
      <div class="upzone" id="vid-zone"><input type="file" accept="video/*" onchange="handleVid(this)"><span class="up-icon">&#127916;</span><span class="up-lbl">DROP VIDEO FILE</span><span class="up-sub">MP4 / AVI / MOV / MKV</span></div>
      <div class="preview-wrap" id="vid-pw"><video id="vid-prv" controls></video><div class="corners"><div class="corner c-tl"></div><div class="corner c-tr"></div><div class="corner c-bl"></div><div class="corner c-br"></div></div></div>
      <button class="abtn abtn-purple" id="vid-btn" onclick="runVideo()" disabled><span>&#10230; ANALYZE FRAMES</span></button>
      <div class="load-wrap" id="vid-load"><svg class="hex-spin" viewBox="0 0 44 44"><polygon points="22,2 40,12 40,32 22,42 4,32 4,12" stroke="#7b2fff" stroke-width="1.5" fill="none" stroke-dasharray="4 2"/></svg><div class="load-txt" style="color:var(--glow2)" id="vid-lt">EXTRACTING FRAMES...</div></div>
      <div class="result" id="vid-res"><div class="r-scan"></div><div class="r-verdict" id="vid-v"></div><div class="r-conf" id="vid-c"></div><div class="cbars"><div class="crow"><span class="clbl">Real</span><div class="ctrack"><div class="cfill real" id="vid-rb"></div></div><span class="cpct real" id="vid-rp">0%</span></div><div class="crow"><span class="clbl">Fake</span><div class="ctrack"><div class="cfill fake" id="vid-fb"></div></div><span class="cpct fake" id="vid-fp">0%</span></div></div></div>
      <div class="reason-box" id="vid-reason"><div class="reason-title" id="vid-rtitle">ANALYSIS REPORT</div><div class="reason-primary" id="vid-rprimary"></div><ul class="evidence-list" id="vid-evidence"></ul><div class="artifact-chips" id="vid-artifacts"></div><div class="conf-explain" id="vid-cexplain"></div></div>
      <div id="fgrid-wrap" style="display:none"><div class="sec-lbl" style="color:var(--glow2);margin-top:.8rem">FRAME BY FRAME ANALYSIS</div><div class="fgrid" id="fgrid"></div></div>
      <button class="remove-btn" id="vid-remove" onclick="removeFile('vid')">&#10005; REMOVE FILE</button>
    </div>
  </div>
  <div class="panel">
    <div class="ph"><div class="pt"><div class="pt-dot" style="background:var(--glow3);box-shadow:0 0 4px var(--glow3)"></div>AUDIO ANALYSIS</div><div class="pid">MOD-03 // Spectrogram CNN</div></div>
    <div class="pb">
      <div class="upzone" id="aud-zone"><input type="file" accept="audio/*" onchange="handleAud(this)"><span class="up-icon">&#127925;</span><span class="up-lbl">DROP AUDIO FILE</span><span class="up-sub">WAV / MP3 / FLAC / M4A</span></div>
      <div class="preview-wrap" id="aud-pw" style="background:transparent;border:none"><audio id="aud-prv" controls style="width:100%;filter:invert(.9) hue-rotate(180deg)"></audio></div>
      <button class="abtn abtn-pink" id="aud-btn" onclick="runAudio()" disabled><span>&#10230; DECODE FREQUENCIES</span></button>
      <div class="load-wrap" id="aud-load"><svg class="hex-spin" viewBox="0 0 44 44"><polygon points="22,2 40,12 40,32 22,42 4,32 4,12" stroke="#ff2f7b" stroke-width="1.5" fill="none" stroke-dasharray="4 2"/></svg><div class="load-txt" style="color:var(--glow3)">COMPUTING MEL SPECTROGRAM...</div></div>
      <div class="result" id="aud-res"><div class="r-scan"></div><div class="r-verdict" id="aud-v"></div><div class="r-conf" id="aud-c"></div><div class="cbars"><div class="crow"><span class="clbl">Real</span><div class="ctrack"><div class="cfill real" id="aud-rb"></div></div><span class="cpct real" id="aud-rp">0%</span></div><div class="crow"><span class="clbl">Fake</span><div class="ctrack"><div class="cfill fake" id="aud-fb"></div></div><span class="cpct fake" id="aud-fp">0%</span></div></div></div>
      <div class="reason-box" id="aud-reason"><div class="reason-title" id="aud-rtitle">ANALYSIS REPORT</div><div class="reason-primary" id="aud-rprimary"></div><ul class="evidence-list" id="aud-evidence"></ul><div class="artifact-chips" id="aud-artifacts"></div><div class="conf-explain" id="aud-cexplain"></div></div>
      <img class="spec-img" id="spec-img" src="" alt="spectrogram">
      <button class="remove-btn" id="aud-remove" onclick="removeFile('aud')">&#10005; REMOVE FILE</button>
    </div>
  </div>
</div>
<div class="arch">
  <div class="arch-inner">
    <div class="arch-ttl">SYSTEM ARCHITECTURE PIPELINE</div>
    <div class="pipeline">
      <div class="pnode"><div class="pbox pb-white"><span class="p-icon">&#128193;</span><span class="p-name">Input</span><span class="p-sub">Media file</span></div></div>
      <div class="parr">&#8594;</div>
      <div class="pnode"><div class="pbox pb-blue"><span class="p-icon">&#9881;</span><span class="p-name">Preprocess</span><span class="p-sub">224x224</span></div></div>
      <div class="parr">&#8594;</div>
      <div class="pnode"><div class="pbox pb-blue"><span class="p-icon">&#129504;</span><span class="p-name">EfficientNet</span><span class="p-sub">B4 1792-dim</span></div></div>
      <div class="parr">+</div>
      <div class="pnode"><div class="pbox pb-purple"><span class="p-icon">&#128202;</span><span class="p-name">FFT Branch</span><span class="p-sub">Freq 256-dim</span></div></div>
      <div class="parr">&#8594;</div>
      <div class="pnode"><div class="pbox pb-pink"><span class="p-icon">&#127925;</span><span class="p-name">Mel CNN</span><span class="p-sub">128x126</span></div></div>
      <div class="parr">&#8594;</div>
      <div class="pnode"><div class="pbox pb-purple"><span class="p-icon">&#128256;</span><span class="p-name">Fusion MLP</span><span class="p-sub">4096 to 2</span></div></div>
      <div class="parr">&#8594;</div>
      <div class="pnode"><div class="pbox pb-blue"><span class="p-icon">&#128269;</span><span class="p-name">Grad-CAM</span><span class="p-sub">XAI heatmap</span></div></div>
      <div class="parr">&#8594;</div>
      <div class="pnode"><div class="pbox pb-green"><span class="p-icon">&#9989;</span><span class="p-name">Decision</span><span class="p-sub">Real / Fake</span></div></div>
    </div>
    <div class="mcards">
      <div class="mcard"><div class="mc-ic">&#128444;</div><div class="mc-nm">IMAGE MODEL</div><div class="mc-acc">99.70%</div><div class="mc-rows"><div class="mc-row"><span class="mck">Architecture</span><span class="mcv">EfficientNet-B4 + FFT</span></div><div class="mc-row"><span class="mck">Parameters</span><span class="mcv">19.7M</span></div><div class="mc-row"><span class="mck">Dataset</span><span class="mcv">140k StyleGAN faces</span></div><div class="mc-row"><span class="mck">Augmentation</span><span class="mcv">MixUp CutMix TTA</span></div></div></div>
      <div class="mcard"><div class="mc-ic">&#127916;</div><div class="mc-nm">VIDEO MODEL</div><div class="mc-acc">~92%</div><div class="mc-rows"><div class="mc-row"><span class="mck">Architecture</span><span class="mcv">Dual-branch CNN</span></div><div class="mc-row"><span class="mck">Parameters</span><span class="mcv">19.7M</span></div><div class="mc-row"><span class="mck">Dataset</span><span class="mcv">FaceForensics++</span></div><div class="mc-row"><span class="mck">Method</span><span class="mcv">16-frame analysis</span></div></div></div>
      <div class="mcard"><div class="mc-ic">&#127925;</div><div class="mc-nm">AUDIO MODEL</div><div class="mc-acc">76.67%</div><div class="mc-rows"><div class="mc-row"><span class="mck">Architecture</span><span class="mcv">EfficientNet-B0</span></div><div class="mc-row"><span class="mck">Parameters</span><span class="mcv">4.3M</span></div><div class="mc-row"><span class="mck">Input</span><span class="mcv">128x126 mel spec</span></div><div class="mc-row"><span class="mck">Augmentation</span><span class="mcv">8 techniques</span></div></div></div>
    </div>
  </div>
</div>
<footer>
  <div class="ft">2026 DEEPSHIELD AI // MULTIMODAL DEEPFAKE FORENSICS // BTech AI and ML Final Year Project</div>
  <div class="fbs"><span class="fb">PyTorch 2.3</span><span class="fb">CUDA 12.1</span><span class="fb">EfficientNet-B4</span><span class="fb">RTX 4050</span></div>
</footer>
</div>
<script>
const API='';
const bgc=document.getElementById('bg-canvas');
const bx=bgc.getContext('2d');
let W,H,pts=[];
function resize(){W=bgc.width=innerWidth;H=bgc.height=innerHeight;}
resize();addEventListener('resize',resize);
class P{constructor(){this.reset();}reset(){this.x=Math.random()*W;this.y=Math.random()*H;this.vx=(Math.random()-.5)*.25;this.vy=(Math.random()-.5)*.25;this.r=Math.random()*1.2+.3;this.a=Math.random()*.35+.1;this.col=Math.random()>.5?'#00c8ff':'#7b2fff';}update(){this.x+=this.vx;this.y+=this.vy;if(this.x<0||this.x>W||this.y<0||this.y>H)this.reset();}draw(){bx.beginPath();bx.arc(this.x,this.y,this.r,0,Math.PI*2);bx.fillStyle=this.col;bx.globalAlpha=this.a;bx.fill();bx.globalAlpha=1;}}
for(let i=0;i<100;i++)pts.push(new P());
let mx=W/2,my=H/2;
addEventListener('mousemove',e=>{mx=e.clientX;my=e.clientY;});
function drawGrid(){bx.strokeStyle='rgba(0,200,255,0.035)';bx.lineWidth=.5;for(let x=0;x<W;x+=60){bx.beginPath();bx.moveTo(x,0);bx.lineTo(x,H);bx.stroke();}for(let y=0;y<H;y+=60){bx.beginPath();bx.moveTo(0,y);bx.lineTo(W,y);bx.stroke();}}
function drawConns(){for(let i=0;i<pts.length;i++){for(let j=i+1;j<pts.length;j++){const dx=pts[i].x-pts[j].x,dy=pts[i].y-pts[j].y,d=Math.sqrt(dx*dx+dy*dy);if(d<70){bx.beginPath();bx.strokeStyle='rgba(0,200,255,'+(0.07*(1-d/70))+')';bx.lineWidth=.3;bx.moveTo(pts[i].x,pts[i].y);bx.lineTo(pts[j].x,pts[j].y);bx.stroke();}}}}
function drawGlow(){const g=bx.createRadialGradient(mx,my,0,mx,my,250);g.addColorStop(0,'rgba(0,200,255,0.035)');g.addColorStop(1,'transparent');bx.fillStyle=g;bx.fillRect(0,0,W,H);}
function anim(){bx.clearRect(0,0,W,H);drawGrid();drawGlow();pts.forEach(p=>{p.update();p.draw();});drawConns();requestAnimationFrame(anim);}
anim();
async function fetchStatus(){try{const r=await fetch(API+'/api/status');const d=await r.json();document.getElementById('nav-device').textContent=d.device.toUpperCase();document.getElementById('nav-gpu').textContent=d.gpu?d.gpu.split(' ').slice(-2).join(' '):'CPU';const n=[d.image_model,d.video_model,d.audio_model].filter(Boolean).length;document.getElementById('nav-models').textContent=n+'/3 READY';}catch(e){document.getElementById('nav-device').textContent='OFFLINE';}}
fetchStatus();
function setResult(pfx,pred,conf,probs){const el=document.getElementById(pfx+'-res');el.className='result on '+(pred===1?'fake':'real');document.getElementById(pfx+'-v').textContent=pred===1?'DEEPFAKE DETECTED':'AUTHENTIC CONTENT';document.getElementById(pfx+'-c').textContent='Confidence: '+conf+'% | Risk: '+(pred===1?'HIGH':'LOW');setTimeout(()=>{setBar(pfx+'-rb',pfx+'-rp',probs.real);setBar(pfx+'-fb',pfx+'-fp',probs.fake);},100);}
function setBar(b,p,v){document.getElementById(b).style.width=v+'%';document.getElementById(p).textContent=parseFloat(v).toFixed(1)+'%';}
function showReason(pfx,reason,pred){if(!reason)return;const cls=pred===1?'fake':'real';const box=document.getElementById(pfx+'-reason');box.className='reason-box on '+cls;document.getElementById(pfx+'-rtitle').textContent=pred===1?'WHY THIS IS FAKE':'WHY THIS IS REAL';document.getElementById(pfx+'-rprimary').textContent=reason.primary_reason||'';const evList=document.getElementById(pfx+'-evidence');evList.innerHTML='';(reason.evidence||[]).forEach(e=>{const li=document.createElement('li');li.textContent=e;evList.appendChild(li);});const chips=document.getElementById(pfx+'-artifacts');chips.innerHTML='';(reason.detected_artifacts||[]).forEach(a=>{const span=document.createElement('span');span.className='achip '+cls;span.textContent=a;chips.appendChild(span);});const ce=document.getElementById(pfx+'-cexplain');if(ce)ce.textContent=reason.confidence_explanation||'';document.getElementById(pfx+'-remove').classList.add('on');}
function removeFile(pfx){if(pfx==='img')imgFile=null;if(pfx==='vid')vidFile=null;if(pfx==='aud')audFile=null;const pw=document.getElementById(pfx+'-pw');if(pw)pw.style.display='none';const prv=document.getElementById(pfx+'-prv');if(prv){prv.src='';if(prv.load)prv.load();}document.getElementById(pfx+'-zone').style.display='block';document.getElementById(pfx+'-res').className='result';document.getElementById(pfx+'-reason').className='reason-box';document.getElementById(pfx+'-remove').classList.remove('on');document.getElementById(pfx+'-btn').disabled=true;const zone=document.getElementById(pfx+'-zone');const inp=zone.querySelector('input[type=file]');if(inp)inp.value='';if(pfx==='img'){document.getElementById('img-gc').style.display='none';}if(pfx==='vid'){document.getElementById('fgrid-wrap').style.display='none';}if(pfx==='aud'){document.getElementById('spec-img').style.display='none';}}
let imgFile=null;
function handleImg(inp){if(!inp.files[0])return;imgFile=inp.files[0];const url=URL.createObjectURL(imgFile);document.getElementById('img-prv').src=url;document.getElementById('img-pw').style.display='block';document.getElementById('img-zone').style.display='none';document.getElementById('img-btn').disabled=false;document.getElementById('img-res').className='result';document.getElementById('img-reason').className='reason-box';document.getElementById('img-gc').style.display='none';document.getElementById('img-remove').classList.remove('on');}
async function runImage(){if(!imgFile)return;document.getElementById('img-btn').disabled=true;document.getElementById('img-load').classList.add('on');document.getElementById('img-pw').classList.add('scanning');try{const fd=new FormData();fd.append('file',imgFile);const r=await fetch(API+'/api/predict/image',{method:'POST',body:fd});const d=await r.json();setResult('img',d.prediction,d.confidence,d.probabilities);if(d.reason)showReason('img',d.reason,d.prediction);if(d.gradcam){document.getElementById('gc-orig').src='data:image/png;base64,'+d.gradcam.original;document.getElementById('gc-heat').src='data:image/png;base64,'+d.gradcam.heatmap;document.getElementById('gc-over').src='data:image/png;base64,'+d.gradcam.overlay;document.getElementById('img-gc').style.display='block';}}catch(e){alert('Error: '+e.message);}finally{document.getElementById('img-load').classList.remove('on');document.getElementById('img-pw').classList.remove('scanning');document.getElementById('img-btn').disabled=false;}}
let vidFile=null;
function handleVid(inp){if(!inp.files[0])return;vidFile=inp.files[0];const url=URL.createObjectURL(vidFile);document.getElementById('vid-prv').src=url;document.getElementById('vid-pw').style.display='block';document.getElementById('vid-zone').style.display='none';document.getElementById('vid-btn').disabled=false;document.getElementById('vid-res').className='result';document.getElementById('vid-reason').className='reason-box';document.getElementById('fgrid-wrap').style.display='none';document.getElementById('vid-remove').classList.remove('on');}
async function runVideo(){if(!vidFile)return;document.getElementById('vid-btn').disabled=true;document.getElementById('vid-load').classList.add('on');let fc=0;const lt=document.getElementById('vid-lt');const ticker=setInterval(()=>{fc++;lt.textContent='FRAME '+fc+' ANALYZED...';},400);try{const fd=new FormData();fd.append('file',vidFile);const r=await fetch(API+'/api/predict/video',{method:'POST',body:fd});const d=await r.json();clearInterval(ticker);setResult('vid',d.prediction,d.confidence,d.probabilities);document.getElementById('vid-c').textContent=d.frames_analyzed+' frames analyzed, '+d.fake_frames+' flagged. Duration: '+d.duration+'s';if(d.reason)showReason('vid',d.reason,d.prediction);if(d.frame_images){const grid=document.getElementById('fgrid');grid.innerHTML='';d.frame_images.forEach(fi=>{const div=document.createElement('div');div.className='fitem';div.innerHTML='<img src="data:image/jpeg;base64,'+fi.data+'"><div class="ftag '+(fi.label==='FAKE'?'f':'r')+'">'+fi.label+'</div>';grid.appendChild(div);});document.getElementById('fgrid-wrap').style.display='block';}}catch(e){clearInterval(ticker);alert('Error: '+e.message);}finally{document.getElementById('vid-load').classList.remove('on');document.getElementById('vid-btn').disabled=false;}}
let audFile=null;
function handleAud(inp){if(!inp.files[0])return;audFile=inp.files[0];const url=URL.createObjectURL(audFile);document.getElementById('aud-prv').src=url;document.getElementById('aud-pw').style.display='block';document.getElementById('aud-zone').style.display='none';document.getElementById('aud-btn').disabled=false;document.getElementById('aud-res').className='result';document.getElementById('aud-reason').className='reason-box';document.getElementById('spec-img').style.display='none';document.getElementById('aud-remove').classList.remove('on');}
async function runAudio(){if(!audFile)return;document.getElementById('aud-btn').disabled=true;document.getElementById('aud-load').classList.add('on');try{const fd=new FormData();fd.append('file',audFile);const r=await fetch(API+'/api/predict/audio',{method:'POST',body:fd});const d=await r.json();setResult('aud',d.prediction,d.confidence,d.probabilities);if(d.reason)showReason('aud',d.reason,d.prediction);if(d.spectrogram){const si=document.getElementById('spec-img');si.src='data:image/png;base64,'+d.spectrogram;si.style.display='block';}}catch(e){alert('Error: '+e.message);}finally{document.getElementById('aud-load').classList.remove('on');document.getElementById('aud-btn').disabled=false;}}
</script>
</body>
</html>""")
html.close()
print("SUCCESS! index.html written correctly.")
from pathlib import Path
p = Path("app/static/index.html")
print("Size:", p.stat().st_size, "bytes")
print("Location:", p.resolve())