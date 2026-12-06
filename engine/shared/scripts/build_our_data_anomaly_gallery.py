#!/usr/bin/env python3
"""Build a local, self-contained gallery for read-only V6 anomaly review.

The renderer owns manifest.json and media. This script only reads the manifest
and writes index.html; it does not load or modify model/trajectory exports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V6 异常 demo 可视化</title>
<style>
:root{color-scheme:dark;--bg:#0b1019;--panel:#131c29;--line:#2b394d;--text:#e7edf5;--muted:#a6b4c7;--accent:#81b6ff;--yellow:#f7d06b;--red:#fb8f91;--green:#70d7b1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;line-height:1.55}a{color:var(--accent)}button,select,input{font:inherit}button,select{background:#1c2a3d;color:var(--text);border:1px solid #435673;border-radius:7px;padding:7px 12px;cursor:pointer}button:hover{background:#2b4060}button:focus-visible,a:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:3px}button[aria-pressed=true]{border-color:var(--accent);background:#214778}button:disabled{opacity:.45;cursor:default}.container{max-width:1510px;margin:0 auto;padding:28px 28px 60px}h1{font-size:27px;margin:0 0 8px;font-weight:650}h2{font-size:20px;margin:0 0 12px}h3{font-size:17px;margin:0 0 8px}p{margin:6px 0 12px}.muted{color:var(--muted)}.small{font-size:13px}.lead{max-width:1140px}.stats,.controls,.formats,.links{display:flex;flex-wrap:wrap;gap:9px;align-items:center}.stats{margin:18px 0}.stat,.badge{display:inline-block;background:#1c2a3d;border-radius:6px;padding:4px 9px;font-size:13px}.badge.pose{color:#d8b1ff}.badge.recovery{color:var(--yellow)}.badge.depth{color:var(--red)}.layout{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(330px,1fr);gap:22px;align-items:start}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:17px}.player-panel{position:sticky;top:15px}video{display:block;width:100%;max-height:72vh;background:#030609;object-fit:contain;border-radius:7px;margin:12px 0}.controls{margin:9px 0}.controls label{display:flex;gap:7px;align-items:center}.controls select{padding:6px 8px}#demo-select{max-width:100%;width:100%}.toolbar{display:flex;gap:15px;justify-content:space-between;align-items:center;flex-wrap:wrap}.status{min-height:56px;background:#0b1523;border:1px solid #314663;border-radius:7px;padding:9px 12px;font-size:14px}.status strong{color:white}.status.warn{border-color:#a17f3e;background:#251f12}#seek{width:100%;accent-color:var(--accent);margin-top:11px;cursor:pointer}.timeline-meta{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}.notice{padding:10px 12px;background:#142235;border-left:3px solid var(--accent);margin:14px 0}.guide{display:grid;gap:9px;margin:15px 0 23px;grid-template-columns:repeat(3,1fr)}.guide p{margin:3px 0 0;font-size:14px}.read-order{display:flex;gap:8px;flex-wrap:wrap;margin:9px 0 15px}.read-order button{font-size:13px}.cards{display:grid;gap:14px}.card{border:1px solid var(--line);background:#121c29;border-radius:10px;padding:15px;scroll-margin-top:12px}.card.active{border-color:#749acf}.card-top{display:flex;justify-content:space-between;gap:8px;align-items:start}.card-top button{flex-shrink:0;font-size:13px}.source-name{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);word-break:break-all}.card p{font-size:14px}.metrics{width:100%;border-collapse:collapse;font-size:12px;margin:9px 0 12px}.metrics th,.metrics td{padding:5px 6px;text-align:right;border-bottom:1px solid #2c3a4d}.metrics th:first-child,.metrics td:first-child{text-align:left}.metrics thead{color:var(--muted)}.metrics .focus{color:var(--yellow);font-weight:650}.thumbs{display:flex;gap:8px;overflow-x:auto;margin-top:10px}.thumbs a{display:block;flex:1;min-width:92px;max-width:180px;text-decoration:none}.thumbs img{width:100%;border-radius:5px;background:#05080b;border:1px solid #354a67}.thumbs span{display:block;text-align:center;font-size:12px}.runs{display:flex;flex-wrap:wrap;gap:6px;margin:9px 0}.runs button{font-size:12px;padding:4px 8px}.downloads{margin-top:15px}.empty{padding:24px;text-align:center;color:var(--muted)}details{margin-top:14px}summary{cursor:pointer;color:var(--accent)}.err{color:var(--red);padding:12px;border:1px solid var(--red);border-radius:7px}.sr-only{position:absolute;left:-10000px}footer{margin-top:22px;font-size:13px;color:var(--muted)}@media(max-width:1050px){.layout{grid-template-columns:1fr}.player-panel{position:static}video{max-height:80vh}.guide{grid-template-columns:1fr}}@media(max-width:600px){.container{padding:18px 12px 40px}.panel{padding:12px}.guide{gap:8px}h1{font-size:23px}.card-top{flex-direction:column}.controls{gap:7px}.controls button{padding:6px 9px}}
</style>
</head>
<body>
<main class="container">
<h1>V6 异常 demo 可视化</h1>
<p class="lead muted">对照同一录制帧的 V5 / V6 位姿：左列 V5、右列 V6；上排未平滑，下排平滑。中下方展示深度与四锚点证据。可以逐帧看开合切换的 HOLD 和下一帧 REJOIN。</p>
<div class="stats" id="stats"></div>
<div class="guide">
 <div class="panel"><span class="badge pose">模型姿态变化</span><p>WiLoR MANO 姿态出现较大的相邻帧转角。深度只修正位置；这个例子不是深度分支切换造成的。</p></div>
 <div class="panel"><span class="badge recovery">V6 暂停后恢复</span><p>开合切换只复制上一帧位姿。下一帧回到 V5，可能把跨两帧运动集中到一次恢复变化中。</p></div>
 <div class="panel"><span class="badge depth">深度融合回退</span><p>深度锚点不足或不一致时，位置退回 WiLoR。回退不等于整幅深度图都缺失，可结合锚点证据查看。</p></div>
</div>
<div class="read-order" id="read-order"></div>
<div class="layout">
 <section class="panel player-panel" aria-label="对照视频播放器">
  <div class="toolbar"><h2 id="player-title">对照视频</h2><div class="formats" aria-label="视频格式"><button id="fmt-mp4" aria-pressed="true">MP4</button><button id="fmt-webm" aria-pressed="false">WebM</button></div></div>
  <label for="demo-select" class="sr-only">选择 demo 或合集</label><select id="demo-select"></select>
  <video id="video" controls playsinline preload="metadata"></video>
  <div id="video-error" class="err" hidden>当前格式无法播放。请切换 MP4 / WebM，或使用下面的下载链接。</div>
  <div class="controls">
   <button id="previous" title="左方向键">← 上一帧</button><button id="play">播放 / 暂停</button><button id="next" title="右方向键">下一帧 →</button>
   <label>速度 <select id="speed"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option><option value="2">2×</option></select></label>
  </div>
  <div class="status" id="frame-status" aria-live="polite"></div>
  <label for="seek" class="sr-only">对照视频帧</label><input id="seek" type="range" min="0" max="0" step="1" value="0">
  <div class="timeline-meta"><span id="clip-position"></span><span>方向键逐帧 · 空格播放</span></div>
  <p class="small muted" id="context-note"></p>
  <div class="links downloads" id="downloads"></div>
  <details><summary>读图说明与数据文件</summary>
   <div class="notice small">帧号与源数据 row 均从 0 开始。片段按源 15 fps 编码，默认 0.5× 回放。上下文区间拼接处会提示省略帧；不要把拼接边界看成原轨迹的跳变。</div>
   <p class="small">坐标为 ZED 左目光学坐标：X 向右、Y 向下、Z 向前，单位米。图中的夹爪形状和尺寸仅用于展示，尚未转换为真机的 TCP / 基坐标标定。</p>
   <p class="small">V6 只在 0/1 切换帧保持位姿；平滑来自 V5 的 XYZ 高斯与 SO(3) 姿态平滑。这次只生成可视化，未修改轨迹。相邻帧变化并不等于有真值证实的估计误差。</p>
   <div class="links"><a href="manifest.json">帧映射 manifest</a><a href="selection_audit.json">异常选择与量化审计</a><a href="qa.json">视频与源数据校验</a><a href="README.md">处理说明</a><a href="contact_sheet.jpg" target="_blank" rel="noopener">全部 demo 关键帧总览</a></div>
  </details>
 </section>
 <section aria-label="异常事件"><h2 id="events-title">重点事件</h2><div id="cards" class="cards"></div></section>
</div>
<footer>以上片段帮助检查估计输出的姿态变化、融合回退及 V6 恢复行为；需要结合录制画面判断实际手部运动。</footer>
</main>
<script id="manifest-data" type="application/json">__MANIFEST__</script>
<script>
'use strict';
const manifest=JSON.parse(document.getElementById('manifest-data').textContent);
const episodes=manifest.episodes || [], fps=Number(manifest.fps || 15);
const video=document.getElementById('video'), picker=document.getElementById('demo-select'), slider=document.getElementById('seek');
const auditById=new Map((manifest.cases || []).map(c=>[c.id,c]));
let selected=episodes.length ? episodes[0].name : 'combined', format=video.canPlayType('video/webm; codecs="vp9"') ? 'webm' : 'mp4', pendingFrame=0, afterLoad=null;
let mappings=[], currentItem=null, activeEvent=null;
const escapeHtml=v=>String(v ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const safePath=v=>{const s=String(v || '');return /^(?:javascript|data):/i.test(s) ? '' : s};
const shortName=name=>String(name).replace(/^episode_/,'');
const labelForKind=kind=>kind==='depth_correction_reset' ? ['depth','深度校正归零 / 回退'] : kind==='depth_fusion_fallback' ? ['depth','深度回退'] : kind==='v6_one_frame_hold_recovery' ? ['recovery','V6 恢复'] : ['pose','模型姿态'];
function sourceMap(ep){return (ep.rows || []).map((row,i)=>({episode:ep.name,row:Number(row),frame_index:ep.source_frame_indices?.[i] ?? ep.frame_indices?.[i] ?? Number(row),time_s:ep.source_time_s?.[i] ?? ep.time_s?.[i] ?? null,ep_frame:i}));}
const perEpisodeMaps=new Map(episodes.map(ep=>[ep.name,sourceMap(ep)]));
const combinedMap=Array.isArray(manifest.combined?.rows) ? manifest.combined.rows.map(x=>{const source=perEpisodeMaps.get(x.episode)?.find(s=>s.row===Number(x.row));return {...source,...x,row:Number(x.row),frame_index:x.frame_index ?? source?.frame_index ?? x.row,time_s:x.time_s ?? source?.time_s ?? null};}) : episodes.flatMap(sourceMap);
const offsets=new Map();let cumulative=0;episodes.forEach(ep=>{offsets.set(ep.name,cumulative);cumulative+=(ep.rows || []).length;});
function itemFor(name){return name==='combined' ? manifest.combined : episodes.find(ep=>ep.name===name);}
function eventsFor(name){return name==='combined' ? episodes.flatMap(ep=>(ep.events || []).map(e=>({...e,episode:ep.name}))) : (itemFor(name)?.events || []).map(e=>({...e,episode:name}));}
function frameForEvent(e){if(selected!=='combined')return Number(e.clip_frame ?? (itemFor(selected)?.rows || []).indexOf(e.row));if(Array.isArray(manifest.combined?.rows))return combinedMap.findIndex(x=>x.episode===e.episode && x.row===e.row);return (offsets.get(e.episode) || 0)+Number(e.clip_frame ?? (itemFor(e.episode)?.rows || []).indexOf(e.row));}
function statusFrame(){return Math.max(0,Math.min(mappings.length-1,Math.floor(video.currentTime*fps+0.001)));}
function setFrame(frame){const f=Math.max(0,Math.min(mappings.length-1,Number(frame)));video.pause();video.currentTime=(f+0.12)/fps;slider.value=String(f);renderStatus(f);}
function renderStatus(forced){const frame=forced ?? statusFrame(), s=mappings[frame];if(!s)return;
 slider.value=String(frame);const ep=itemFor(s.episode), before=mappings[frame-1];
 const discontinuity=before && (before.episode!==s.episode || s.row!==before.row+1);
 const fallback=(ep?.fallback_rows || []).includes(s.row);
 const related=eventsFor(selected).filter(e=>(e.focus_rows || [e.row]).includes(s.row) && e.episode===s.episode);
 const preciseTime=s.time_s ?? related.find(e=>e.row===s.row)?.time_s;
 const timeText=preciseTime==null ? '录制时间未提供' : `录制时间 ${Number(preciseTime).toFixed(6)} s`;
 const detail=related.length ? related.map(e=>e.title_zh).join(' · ') : (fallback ? 'WiLoR 位置回退帧' : '事件上下文');
 const el=document.getElementById('frame-status');el.classList.toggle('warn',Boolean(discontinuity || fallback));
 el.innerHTML=`<strong>${escapeHtml(shortName(s.episode))}</strong><br>源帧 ${s.frame_index}（row ${s.row}） · ${timeText}<br><span class="small">${discontinuity ? '⚑ 已省略两个区间之间的上下文 · ' : ''}${escapeHtml(detail)}</span>`;
 document.getElementById('clip-position').textContent=`视频帧 ${frame+1} / ${mappings.length} · ${(frame/fps).toFixed(2)} s`;
}
function metricsHtml(event){const c=auditById.get(event.id), m=c?.metrics || event.metrics;
 if(!m)return '';
 if(m.fallback_frames!=null){const rows=event.focus_rows || [];return `<p><strong>${m.fallback_frames} 帧</strong>未采用可信深度校正${rows.length ? `（源 row ${escapeHtml(ranges(rows).map(r=>r.join('–')).join('、'))}）` : ''}。</p>`;}
 if(!m.raw && !m.smoothed)return '';
 const fmt=x=>Number.isFinite(Number(x)) ? Number(x).toFixed(2) : '—';
 const body=['raw','smoothed'].map(stage=>{const x=m[stage] || {}, stageName=stage==='raw'?'未平滑':'平滑后';return `<tr><td>${stageName}</td><td>${fmt(x.v5_translation_step_mm)}</td><td class="${c?.metric==='translation' && c?.stage===stage?'focus':''}">${fmt(x.v6_translation_step_mm)}</td><td>${fmt(x.v5_rotation_step_deg)}</td><td class="${c?.metric==='rotation' && c?.stage===stage?'focus':''}">${fmt(x.v6_rotation_step_deg)}</td></tr>`;}).join('');
 return `<table class="metrics"><thead><tr><th>本事件相邻帧变化</th><th>V5 mm</th><th>V6 mm</th><th>V5 °</th><th>V6 °</th></tr></thead><tbody>${body}</tbody></table>`;
}
function ranges(rows){const sorted=[...new Set(rows)].sort((a,b)=>a-b), out=[];sorted.forEach(row=>{const last=out[out.length-1];if(last && row===last[1]+1)last[1]=row;else out.push([row,row]);});return out;}
function renderCards(){const evs=eventsFor(selected);document.getElementById('events-title').textContent=`重点事件 · ${evs.length} 个`;
 document.getElementById('cards').innerHTML=evs.length ? evs.map(e=>{const c=auditById.get(e.id),[css,label]=labelForKind(e.kind),description=e.description_zh || c?.explanation_zh || '';
 const thumbs=(e.images || []).map(x=>`<a href="${escapeHtml(safePath(x.image))}" target="_blank" rel="noopener"><img loading="lazy" src="${escapeHtml(safePath(x.image))}" alt="${escapeHtml(e.title_zh)} 源 row ${x.row}"><span>源帧 ${x.row} · 放大</span></a>`).join('');
 const runs=e.kind==='depth_fusion_fallback' ? `<div class="runs">${ranges(e.focus_rows || []).map(r=>`<button data-run-row="${r[0]}" data-run-ep="${escapeHtml(e.episode)}">回退 ${r[0]===r[1]?r[0]:r.join('–')}</button>`).join('')}</div>` : '';
 return `<article class="card ${activeEvent===e.id?'active':''}" id="card-${escapeHtml(e.id)}"><div class="card-top"><div><span class="badge ${css}">${label}</span><h3>${escapeHtml(e.title_zh)}</h3></div><button data-event="${escapeHtml(e.id)}">跳到事件</button></div><div class="source-name">${escapeHtml(e.episode)} · 源帧 ${e.frame_index ?? e.row}${e.time_s==null?'':` · ${Number(e.time_s).toFixed(6)} s`}</div>${metricsHtml(e)}<p>${escapeHtml(description)}</p>${runs}${thumbs?`<div class="thumbs">${thumbs}</div>`:''}</article>`;}).join('') : '<div class="empty">此片段没有单独事件记录。</div>';
 document.querySelectorAll('[data-event]').forEach(b=>b.addEventListener('click',()=>jumpEvent(evs.find(e=>e.id===b.dataset.event))));
 document.querySelectorAll('[data-run-row]').forEach(b=>b.addEventListener('click',()=>{const row=Number(b.dataset.runRow),ep=b.dataset.runEp;let f=selected==='combined' ? mappings.findIndex(x=>x.episode===ep && x.row===row) : mappings.findIndex(x=>x.row===row);setFrame(f);}));
}
function jumpEvent(event){if(!event)return;activeEvent=event.id;setFrame(frameForEvent(event));renderCards();}
function reloadMedia(frame=0){pendingFrame=frame;const media=format==='webm' ? currentItem?.video_webm : currentItem?.video;
 document.getElementById('video-error').hidden=true;document.getElementById('fmt-mp4').setAttribute('aria-pressed',format==='mp4');document.getElementById('fmt-webm').setAttribute('aria-pressed',format==='webm');
 document.getElementById('fmt-mp4').disabled=!currentItem?.video;document.getElementById('fmt-webm').disabled=!currentItem?.video_webm;
 video.poster=safePath(currentItem?.poster);video.src=safePath(media);video.load();video.playbackRate=Number(document.getElementById('speed').value);
}
function choose(name, event=null){selected=name;currentItem=itemFor(name);if(!currentItem)return;picker.value=name;activeEvent=event?.id || null;
 mappings=name==='combined'?combinedMap:perEpisodeMaps.get(name) || [];slider.max=String(Math.max(0,mappings.length-1));
 document.getElementById('player-title').textContent=name==='combined'?`${episodes.length} 个 demo 异常合集`:`Demo ${currentItem.number ?? episodes.indexOf(currentItem)+1}`;
 const breaks=mappings.slice(1).filter((x,i)=>x.episode!==mappings[i].episode || x.row!==mappings[i].row+1).length;
 document.getElementById('context-note').textContent=`${mappings.length} 帧事件上下文${breaks?`，含 ${breaks} 处区间拼接（间隔帧未展示）`:''}。片段内源帧顺序与原记录一致。`;
 document.getElementById('downloads').innerHTML=[currentItem.video?`<a href="${escapeHtml(safePath(currentItem.video))}" download>下载 MP4</a>`:'',currentItem.video_webm?`<a href="${escapeHtml(safePath(currentItem.video_webm))}" download>下载 WebM</a>`:''].join('');
 if(!currentItem[format==='mp4'?'video':'video_webm'])format=currentItem.video?'mp4':'webm';renderCards();reloadMedia(event?frameForEvent({...event,episode:name}):0);renderStatus(0);
}
function renderNavigation(){const fallbackCount=episodes.reduce((n,e)=>n+(e.fallback_rows || []).length,0),eventCount=episodes.reduce((n,e)=>n+(e.events || []).length,0);
 document.getElementById('stats').innerHTML=[`${episodes.length} 个 demo`,`${eventCount} 个重点事件`,`${fallbackCount} 帧深度回退`,`源 ${fps} fps · 默认 0.5×`].map(s=>`<span class="stat">${s}</span>`).join('');
 picker.innerHTML=(manifest.combined?'<option value="combined">全部异常片段 · 合集</option>':'')+episodes.map((e,i)=>`<option value="${escapeHtml(e.name)}">Demo ${e.number ?? i+1} · ${escapeHtml(shortName(e.name))}</option>`).join('');
 const recommendations=[['105605','先看：原始姿态变化','raw_rotation_max'],['105501','再看：V6 暂停后恢复','raw_recovery_xyz_max'],['110026','最后：深度回退','depth_fallback_8f2651']];
 document.getElementById('read-order').innerHTML='<span class="small muted">建议阅读顺序</span>'+recommendations.map(([code,label,id])=>{const e=episodes.find(ep=>ep.name.includes(code));return e?`<button data-recommend="${escapeHtml(e.name)}" data-recommend-event="${id}">${label}</button>`:'';}).join('');
 document.querySelectorAll('[data-recommend]').forEach(b=>b.addEventListener('click',()=>{const e=itemFor(b.dataset.recommend);choose(e.name,(e.events || []).find(ev=>ev.id===b.dataset.recommendEvent));}));
}
picker.addEventListener('change',()=>choose(picker.value));
document.getElementById('fmt-mp4').addEventListener('click',()=>{format='mp4';reloadMedia(statusFrame());});
document.getElementById('fmt-webm').addEventListener('click',()=>{format='webm';reloadMedia(statusFrame());});
document.getElementById('speed').addEventListener('change',e=>{video.playbackRate=Number(e.target.value);});
document.getElementById('previous').addEventListener('click',()=>setFrame(statusFrame()-1));
document.getElementById('next').addEventListener('click',()=>setFrame(statusFrame()+1));
function togglePlay(){if(video.paused)video.play().catch(()=>{document.getElementById('video-error').hidden=false;});else video.pause();}
document.getElementById('play').addEventListener('click',togglePlay);slider.addEventListener('input',()=>setFrame(Number(slider.value)));
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA','BUTTON'].includes(e.target.tagName))return;if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();setFrame(statusFrame()+(e.key==='ArrowRight'?1:-1));}if(e.code==='Space'){e.preventDefault();togglePlay();}});
video.addEventListener('loadedmetadata',()=>{video.playbackRate=Number(document.getElementById('speed').value);setFrame(pendingFrame);if(afterLoad){afterLoad();afterLoad=null;}});
video.addEventListener('error',()=>{document.getElementById('video-error').hidden=false;});
video.addEventListener('timeupdate',()=>renderStatus());video.addEventListener('seeked',()=>renderStatus());
if(video.requestVideoFrameCallback){const cb=()=>{renderStatus();video.requestVideoFrameCallback(cb);};video.requestVideoFrameCallback(cb);}
renderNavigation();const first=episodes.find(e=>e.name.includes('105605')) || episodes[0];if(first)choose(first.name);else document.getElementById('cards').innerHTML='<div class="empty">未找到可展示的 demo。</div>';
</script>
</body>
</html>
'''


def build(manifest_path: Path, output: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise ValueError("manifest has no episodes")
    if float(manifest.get("fps", 15)) <= 0:
        raise ValueError("fps must be positive")
    for episode in episodes:
        rows = episode.get("rows", [])
        if not rows or len(rows) != episode.get("frames", len(rows)):
            raise ValueError(f"{episode['name']}: frames must match nonempty rows")
        if any(b <= a for a, b in zip(rows, rows[1:])):
            raise ValueError(f"{episode['name']}: source rows must be strictly increasing")
        if set(episode.get("fallback_rows", [])) - set(rows):
            raise ValueError(f"{episode['name']}: fallback rows missing from video mapping")
        for event in episode.get("events", []):
            clip_frame = event.get("clip_frame", rows.index(event["row"]))
            if not 0 <= clip_frame < len(rows) or rows[clip_frame] != event["row"]:
                raise ValueError(f"{event['id']}: event clip_frame does not match source row")
    combined = manifest.get("combined", {})
    if combined and not combined.get("rows"):
        if combined.get("frames", 0) != sum(len(e["rows"]) for e in episodes):
            raise ValueError("combined without explicit mapping must concatenate episode clips")
    # Keep only evidence used by cards. Full audit timelines remain separately
    # available in selection_audit.json instead of duplicating them in HTML.
    embedded = dict(manifest)
    embedded["cases"] = [{k: v for k, v in c.items() if k != "timeline"}
                         for c in manifest.get("cases", [])]
    embedded["episodes"] = [dict(e, events=[{k: v for k, v in event.items()
                                                   if k != "timeline"}
                                            for event in e.get("events", [])])
                            for e in episodes]
    encoded = json.dumps(embedded, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__MANIFEST__", encoded), encoding="utf-8")
    return {"html": str(output), "episodes": len(episodes),
            "events": sum(len(e.get("events", [])) for e in episodes),
            "fallback_frames": sum(len(e.get("fallback_rows", [])) for e in episodes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("our_data/processed_v6/anomaly_review/manifest.json"))
    parser.add_argument("--output", type=Path, help="Defaults to index.html beside manifest")
    args = parser.parse_args()
    result = build(args.manifest, args.output or args.manifest.parent / "index.html")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
