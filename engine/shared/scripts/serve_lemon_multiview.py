#!/usr/bin/env python3
"""Local frame viewer and downloads for incrementally verified stereo episodes."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from lemon_multiview_data import OUT

LOCK = threading.RLock()
PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Head / Fix 双目检查</title>
<style>body{font:15px system-ui;background:#10151d;color:#edf2f8;margin:24px auto;max-width:1320px;padding:0 20px}h1{font-size:25px}p{color:#aebdce}select,button,a{color:#edf2f8;background:#202c3c;padding:9px 12px;border:1px solid #415369;border-radius:7px}nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:20px 0}.images{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{width:100%;background:#05080c;border-radius:7px;min-height:100px}input{width:100%;margin:20px 0}small{color:#9cb1c7}#detail{white-space:pre-line;line-height:1.7}@media(max-width:800px){.images{grid-template-columns:1fr}}a{text-decoration:none}</style>
<h1>Head / Fix 双目数据检查</h1><p id="progress">正在读取已完成数据…</p>
<nav><select id="role"><option value="head">Head 双目</option><option value="fix">Fix 双目</option></select><select id="episode"></select><select id="kind"><option value="rgb">去臂＋当前夹爪</option><option value="cleaned_rgb">去臂图像</option><option value="depth">对齐深度</option><option value="arm_removal_mask">去臂掩码</option></select><a id="download">下载本条 NPZ</a></nav>
<div id="detail"></div><input id="frame" type="range" min="0" max="0" value="0"><small id="frameLabel"></small>
<div class="images"><div><p>原始 RGB · 左目 / 右目</p><img id="raw"></div><div><p id="processedTitle">处理结果 · 左目 / 右目</p><img id="processed"></div></div>
<p>右目 RGB 来自实际采集。右目深度由左目实测深度按标定重投影，缺失处保持空值。动作与相机位姿均使用同一 marker 坐标系。</p>
<script>
let state={}, timer;const $=id=>document.getElementById(id);
async function refresh(){let r=await fetch('/api/status');state=await r.json();let a=state.episodes||{};let h=a.head||[],f=a.fix||[];$('progress').textContent=`已完成：Head ${h.length}/53 条，Fix ${f.length}/53 条。训练使用通过质检的 48 条；其余条目保留用于检查。`;let previous=$('episode').value,rows=a[$('role').value]||[];$('episode').replaceChildren(...rows.map(v=>{let o=document.createElement('option');o.value=v.episode;o.textContent=v.episode;return o}));if(rows.some(v=>v.episode===previous))$('episode').value=previous;selected();}
function selected(){let rows=(state.episodes||{})[$('role').value]||[],r=rows.find(x=>x.episode===$('episode').value);if(!r){$('detail').textContent='本路首条数据正在处理中';return}let n=r.frames;$('frame').max=n-1;if(+$('frame').value>=n)$('frame').value=0;$('detail').textContent=`${n} 帧 · 有效动作 ${r.valid_frames} 帧 · ${r.training_eligible?'训练集候选':'已隔离，仅供检查'}\n双目 RGB-D，180 × 320；动作维度 10，相机位姿编码 18`;$('download').href=`/files/data/${$('role').value}/episodes/${r.episode}.npz`;show();}
function show(){if(!$('episode').value)return;let i=$('frame').value,q=`role=${$('role').value}&episode=${encodeURIComponent($('episode').value)}&frame=${i}`;$('frameLabel').textContent=`帧 ${i} / ${$('frame').max}`;$('raw').src='/api/frame?'+q+'&kind=raw_rgb';$('processed').src='/api/frame?'+q+'&kind='+$('kind').value;}
$('role').onchange=()=>{selected();refresh()};$('episode').onchange=selected;$('kind').onchange=show;$('frame').oninput=()=>{clearTimeout(timer);timer=setTimeout(show,100)};refresh().catch(e=>$('progress').textContent=e);setInterval(()=>refresh().catch(()=>{}),15000);
</script></html>'''


def status():
    result = dict(episodes={})
    for role in ('head', 'fix'):
        rows = []
        for p in sorted((OUT / 'data' / role / 'diagnostics').glob('*.json')):
            d = json.loads(p.read_text())
            rows.append({k: d[k] for k in ('episode', 'frames', 'valid_frames', 'training_eligible')})
        result['episodes'][role] = rows
    return result


@lru_cache(maxsize=4)
def field(path, name):
    with np.load(path, allow_pickle=False) as z:
        return z[name].copy()


class Handler(BaseHTTPRequestHandler):
    def data(self, content, content_type, status_code=200):
        self.send_response(status_code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == '/':
                return self.data(PAGE.encode(), 'text/html; charset=utf-8')
            if parsed.path == '/api/status':
                return self.data(json.dumps(status()).encode(), 'application/json')
            if parsed.path == '/api/frame':
                params = parse_qs(parsed.query)
                role = params['role'][0]
                name = params['episode'][0]
                kind = params['kind'][0]
                if role not in ('head', 'fix') or not name.startswith('episode_') or Path(name).name != name:
                    raise ValueError('Invalid episode')
                if kind not in ('raw_rgb', 'cleaned_rgb', 'rgb', 'depth', 'arm_removal_mask'):
                    raise ValueError('Invalid image mode')
                p = OUT / 'data' / role / 'episodes' / (name + '.npz')
                index = int(params['frame'][0])
                with LOCK:
                    frames = field(str(p), kind)
                    if index < 0 or index >= len(frames):
                        raise ValueError('Frame out of range')
                    value = frames[index].copy()
                if kind == 'depth':
                    pics = []
                    for z in value:
                        im = cv2.applyColorMap(np.clip(z / 2. * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                        im[z == 0] = 0
                        pics.append(im)
                elif kind == 'arm_removal_mask':
                    pics = [cv2.cvtColor(im * 255, cv2.COLOR_GRAY2BGR) for im in value]
                else:
                    pics = [cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in value]
                ok, encoded = cv2.imencode('.jpg', np.hstack(pics), [cv2.IMWRITE_JPEG_QUALITY, 92])
                assert ok
                return self.data(encoded.tobytes(), 'image/jpeg')
            if parsed.path.startswith('/files/'):
                p = (OUT / parsed.path[len('/files/'):]).resolve()
                if not p.is_relative_to((OUT / 'data').resolve()) or p.suffix != '.npz' or not p.is_file():
                    raise ValueError('Unavailable data file')
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Disposition', 'attachment; filename="' + p.name + '"')
                self.send_header('Content-Length', str(p.stat().st_size))
                self.end_headers()
                with p.open('rb') as stream:
                    for block in iter(lambda: stream.read(1 << 20), b''):
                        self.wfile.write(block)
                return
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.data(str(exc).encode(), 'text/plain; charset=utf-8', 400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8917)
    args = parser.parse_args()
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
