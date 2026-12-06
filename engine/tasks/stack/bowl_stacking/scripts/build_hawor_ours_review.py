#!/usr/bin/env python3
"""Build a synchronized comparison viewer and a fixed-frame scientific review figure."""
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'our_data/1112_50_hawor_ours_compare'
CHAINS = [[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12],[0,13,14,15,16],[0,17,18,19,20]]
CYAN, PINK, GREEN = '#00aeca', '#d951ba', '#34b868'


def build_viewer():
    html = (ROOT/'scripts/hawor_fixed_viewer.html').read_text()

    def replace(old, new):
        nonlocal html
        assert html.count(old) == 1, old[:80]
        html = html.replace(old, new)

    def function(start, end, new):
        nonlocal html
        a, b = html.index(start), html.index(end)
        html = html[:a]+new+'\n'+html[b:]

    replace('<title>HaWoR · 5 条固定相机点云</title>', '<title>HaWoR × ours · 同帧对比</title>')
    replace('HaWoR <span style="font-weight:400;color:#9ab0c8">/ 固定相机 · 5 条试跑</span>',
            'HaWoR × ours <span style="font-weight:400;color:#9ab0c8">/ 同帧对比</span>')
    replace('1112_50 · 原始手部预测叠加实测 RGB-D 点云', '1112_50 · 固定相机 · 左右目投影与同坐标系点云')
    replace('>诊断数据</a>', '>逐段指标</a>')
    replace('<input id="mesh" type="checkbox" checked>', '<input id="mesh" type="checkbox">')
    replace('<input id="reference" type="checkbox">现有双目骨架（参考）',
            '<input id="reference" type="checkbox" checked>ours 的 nn_v5 骨架')
    replace('<span class="legend gold">右手</span><span class="cyan">左手</span><span class="pink">双目参考</span>',
            '<label><input id="centers" type="checkbox" checked>抓取中心</label><span class="legend cyan">● HaWoR</span><span class="pink">● nn_v5</span><span style="color:#74ef9c">● ours 最终中心</span>')
    replace('<span id="depthNote">HaWoR 保留原始单目深度；点云来自同帧实测深度。</span>',
            '<label>RGB 视角 <select id="rgbView" aria-label="RGB视角"><option value="left">左目</option><option value="right">右目</option></select></label><label><input id="rgbFocus" type="checkbox" checked>放大手部</label><label><input id="observations" type="checkbox">Sapiens2 观测</label>')
    replace('<div class="caption">同帧 RGB + HaWoR 投影</div>', '<div class="caption" id="rgbCaption">同帧 RGB 投影</div>')
    replace('Z 差为预测关节与投影像素实测深度的粗略比较，受皮肤厚度、遮挡和背景影响。',
            '青色为 HaWoR，紫色为 ours 使用的 nn_v5 骨架，绿色点为 ours 最终抓取中心。ours 的目标引导修复只修改中心 XYZ；关节差是方法间差异，不是真值误差。黄色 Sapiens2 点是 nn_v5 的拟合输入。')
    function('function projection(', 'function line(', r'''function projection(width,height,flat=false){const [iw,ih]=state.data.image_size,right=flat&&el('rgbView').value==='right',K=right?state.data.K_right:state.data.K,b=flat?(state.rgbBounds||[0,0,iw,ih]):[0,0,iw,ih],scale=Math.min(width/b[2],height/b[3]),x0=(width-b[2]*scale)/2-b[0]*scale,y0=(height-b[3]*scale)/2-b[1]*scale,M=viewMatrix(),target=state.target,cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);return p=>{if(!finite(p))return null;let camera=apply(M,p);if(right)camera[0]-=state.data.stereo_baseline_m;if(!flat){const d=camera.map((v,i)=>v-target[i]),side=cy*d[0]+sy*d[2],depth=-sy*d[0]+cy*d[2];camera=[side+target[0],cp*d[1]-sp*depth+target[1],sp*d[1]+cp*depth+target[2]]}if(camera[2]<=.02)return null;let x=x0+scale*(K[0][0]*camera[0]/camera[2]+K[0][2]),y=y0+scale*(K[1][1]*camera[1]/camera[2]+K[1][2]);if(!flat){x=(x-width/2)*state.zoom+width/2+state.pan[0];y=(y-height/2)*state.zoom+height/2+state.pan[1]}return[x,y,camera[2]]}}
function cropBounds(){const [iw,ih]=state.data.image_size;if(!on('rgbFocus'))return[0,0,iw,ih];const right=el('rgbView').value==='right',K=right?state.data.K_right:state.data.K,M=viewMatrix(),points=[...(state.frame.reference_skeleton||[]),...state.frame.hands.flatMap(h=>h.skeleton),state.frame.ours_center],uv=[];for(const p of points){if(!finite(p))continue;const q=apply(M,p);if(right)q[0]-=state.data.stereo_baseline_m;if(q[2]>.02)uv.push([K[0][0]*q[0]/q[2]+K[0][2],K[1][1]*q[1]/q[2]+K[1][2]])}if(!uv.length)return[0,0,iw,ih];const xs=uv.map(p=>p[0]),ys=uv.map(p=>p[1]),cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2,size=Math.min(ih,Math.max(240,Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))+100));return[Math.max(0,Math.min(iw-size,cx-size/2)),Math.max(0,Math.min(ih-size,cy-size/2)),size,size]}''')
    function('function skeletons(', 'function cloud(', r'''function skeletons(c,project){const f=state.frame;if(on('reference')&&f.reference_skeleton){for(const chain of chains)line(c,chain.map(i=>f.reference_skeleton[i]),project,'#dc94fc',2);for(const p of f.reference_skeleton)dot(c,p,project,'#dc94fc',2.4)}if(on('skeleton'))for(const hand of f.hands){const color=hand.side==='right'?'#ffcf6d':'#59dbe8';for(const chain of chains)line(c,chain.map(i=>hand.skeleton[i]),project,color,2,hand.interpolated_box);for(const p of hand.skeleton)dot(c,p,project,color,2.4)}if(on('centers')){dot(c,f.hawor_center,project,'#59dbe8',5);dot(c,f.ours_center,project,f.ours_valid?'#74ef9c':'#ffad80',5);if(f.ours_valid)line(c,[f.hawor_center,f.ours_center],project,'#e4eaf5',1,true)}}''')
    replace('实测 RGB-D 点云 + HaWoR · ${f.marker_valid?', '实测点云 + 两套骨架 · ${f.marker_valid?')
    function('function rgb(', 'function render(', r'''function rgb(){if(!state.assets)return;const[c,w,h]=ctx('rgb'),image=state.assets.image,b=cropBounds(),s=Math.min(w/b[2],h/b[3]),x=(w-b[2]*s)/2,y=(h-b[3]*s)/2;state.rgbBounds=b;c.drawImage(image,b[0],b[1],b[2],b[3],x,y,b[2]*s,b[3]*s);if(on('rgbOverlay'))skeletons(c,projection(w,h,true));if(on('observations')){const uv=el('rgbView').value==='right'?state.frame.right_uv:state.frame.left_uv;uv.forEach((p,i)=>{if(state.frame.stereo_supported[i]&&p.every(Number.isFinite)){c.beginPath();c.arc(x+(p[0]-b[0])*s,y+(p[1]-b[1])*s,3,0,Math.PI*2);c.strokeStyle='#ffe082';c.lineWidth=1.3;c.stroke()}})}el('rgbCaption').textContent=`${el('rgbView').value==='right'?'右':'左'}目 · 同帧投影${on('rgbFocus')?' · 手部放大':''}` }''')
    replace("const key=state.episode+':'+f.row;", "const key=state.episode+':'+f.row+':'+el('rgbView').value;")
    replace('img.src=new URL(f.rgb,base)', "img.src=new URL(el('rgbView').value==='right'?f.rgb_right:f.rgb,base)")
    a=html.index('const hands=f.hands.map(')
    b=html.index(';render();const address=',a)
    html=html[:a]+r'''const stats=state.data.comparison;el('stats').textContent=`本帧：关节差 ${f.joint_difference_mm.toFixed(1)} mm · 腕对齐后 ${f.root_relative_difference_mm.toFixed(1)} mm · 中心差 ${f.center_difference_mm===null?'动作无效':f.center_difference_mm.toFixed(1)+' mm'}${f.ours_repaired?' · ours XYZ 插值帧':''}　｜　全段：关节差中位数 ${stats.joint_disagreement_mm.median.toFixed(1)} mm · ours 有效动作 ${stats.common_action_frames}/${stats.frames}。这些差异不代表真值误差。`'''+html[b:]
    replace("['scene','mesh','skeleton','reference','rgbOverlay','pointSize']", "['scene','mesh','skeleton','reference','rgbOverlay','pointSize','centers','rgbFocus','observations']")
    replace("const canvas=el('cloud');", "el('rgbView').onchange=()=>loadFrame(state.wanted);\nconst canvas=el('cloud');")
    (OUT/'index.html').write_text(html)


def project(p,K,baseline=0):
    p=p.copy();p[:,0]-=baseline
    uv=p@K.T
    return uv[:,:2]/uv[:,2:]


def build_figure():
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.unicode_minus':False})
    summary=json.loads((OUT/'summary.json').read_text())
    fig,axes=plt.subplots(5,3,figsize=(13,14),facecolor='#fafbfe')
    for row,item in enumerate(summary['episodes']):
        name=item['episode'];base=OUT/'episodes'/name;i=item['review_frame']
        display=json.loads((base/'episode.json').read_text());frame=display['frames_data'][i]
        with np.load(ROOT/'our_data/1112_50_hawor_fix5/episodes'/name/'hawor.npz') as z:
            a=z['joints_camera_m'][0,i];K=z['K'];M=z['T_camera_marker'][i]
        points=np.asarray(frame['reference_skeleton']);b=points@M[:3,:3].T+M[:3,3]
        center=np.asarray(frame['ours_center'])@M[:3,:3].T+M[:3,3]
        Kr=np.asarray(display['K_right']);baseline=display['stereo_baseline_m']
        uv_a,uv_b=project(a,K),project(b,K)
        right_a,right_b=project(a,Kr,baseline),project(b,Kr,baseline)
        left=cv2.cvtColor(cv2.imread(str(base/frame['rgb'])),cv2.COLOR_BGR2RGB)
        right=cv2.cvtColor(cv2.imread(str(base/frame['rgb_right'])),cv2.COLOR_BGR2RGB)
        for col,(image,ha,nb,k,bs) in enumerate([(left,uv_a,uv_b,K,0),(left,uv_a,uv_b,K,0),(right,right_a,right_b,Kr,baseline)]):
            ax=axes[row,col];ax.imshow(image)
            both=np.concatenate([ha,nb]);lo=both.min(0);hi=both.max(0);mid=(lo+hi)/2
            size=max(240,np.max(hi-lo)+90)
            if col<2:
                # The two left-view panels use exactly the same crop.
                uv=ha if col==0 else nb;color=CYAN if col==0 else PINK
                for chain in CHAINS:ax.plot(uv[chain,0],uv[chain,1],color=color,lw=1.8,marker='.',ms=5)
            else:
                for uv,color in [(ha,CYAN),(nb,PINK)]:
                    for chain in CHAINS:ax.plot(uv[chain,0],uv[chain,1],color=color,lw=1.6,marker='.',ms=4)
            cuv=project(center[None],k,bs)[0]
            if col!=0:
                ax.scatter(*cuv,s=65,facecolors='none',edgecolors=GREEN,linewidths=2,zorder=5)
            ax.set_xlim(max(0,mid[0]-size/2),min(image.shape[1],mid[0]+size/2))
            ax.set_ylim(min(image.shape[0],mid[1]+size/2),max(0,mid[1]-size/2))
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color('#d9e0eb')
            if row==0:ax.set_title(['左目 · HaWoR','左目 · nn_v5 / ours 中心','右目 · 两套投影'][col],fontproperties=font,fontsize=13,pad=11)
            if col==0:ax.set_ylabel(f'第 {row+1} 条 · 帧 {i}\n{frame["time_s"]:.2f} 秒',fontproperties=font,fontsize=11,labelpad=12)
            if col==2:ax.set_xlabel(f'整段关节差中位数 {item["joint_disagreement_mm"]["median"]:.1f} mm',fontproperties=font,fontsize=10)
    fig.suptitle('HaWoR 与 ours：相同帧、相同标定，直接投影到原始图像',fontproperties=font,fontsize=18,y=.985)
    fig.text(.5,.953,'青色：HaWoR    紫色：nn_v5 骨架    绿色圆圈：ours 最终抓取中心',ha='center',fontproperties=font,fontsize=11)
    fig.text(.5,.018,'每段固定取首次闭合切换帧；未按效果挑帧。ours 只修复中心轨迹，手指仍来自 nn_v5。\n这 5 段没有独立真值，图示及方法间距离只能用于诊断。',ha='center',fontproperties=font,fontsize=10,color='#49546b')
    fig.subplots_adjust(left=.075,right=.99,top=.92,bottom=.06,hspace=.21,wspace=.06)
    fig.savefig(OUT/'comparison.png',dpi=145,facecolor=fig.get_facecolor())
    fig.savefig(OUT/'comparison.pdf',facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':
    build_viewer()
    build_figure()
    print(OUT/'index.html')
    print(OUT/'comparison.png')
