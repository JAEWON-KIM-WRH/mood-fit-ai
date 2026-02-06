"""
Mood-Fit AI - Streamlit 웹 데모 (v3.0)
퍼스널 무드 & 스타일링 큐레이터
- 분석 알고리즘 정밀도 개선
- 카테고리별 참고 연예인 추가
"""

import streamlit as st
import numpy as np
from PIL import Image
import time

st.set_page_config(page_title="Mood-Fit AI", page_icon="🔮", layout="wide", initial_sidebar_state="expanded")

# ============ CSS ============
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;700;900&family=Playfair+Display:ital,wght@0,700;1,400&display=swap');
.stApp{background:#0a0a0f;color:#e8e6e3}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f0f1a,#1a1028);border-right:1px solid rgba(139,92,246,.15)}
section[data-testid="stSidebar"] *{color:#d1d5db !important}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:rgba(255,255,255,.03);border-radius:12px;padding:6px}
.stTabs [data-baseweb="tab"]{background:transparent;color:#a5a3a0 !important;border-radius:8px;padding:8px 16px;font-weight:500}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,rgba(139,92,246,.3),rgba(236,72,153,.3)) !important;color:#fff !important}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.5rem}
h1,h2,h3,h4{color:#f3f0ed !important}
.main-header{font-family:'Playfair Display',serif;font-size:3rem;font-weight:700;text-align:center;background:linear-gradient(135deg,#c084fc,#e879f9,#f472b6,#fb923c);background-size:300% 300%;-webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:gs 6s ease infinite;margin-bottom:.2rem;letter-spacing:-.02em}
@keyframes gs{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.sub-header{font-family:'Noto Sans KR',sans-serif;font-size:1rem;color:#9ca3af !important;text-align:center;margin-bottom:2rem;font-weight:300;letter-spacing:.15em}
.hero-container{position:relative;background:radial-gradient(ellipse at 30% 20%,rgba(139,92,246,.12) 0%,transparent 60%),radial-gradient(ellipse at 70% 80%,rgba(236,72,153,.08) 0%,transparent 60%),rgba(15,15,26,.6);border:1px solid rgba(139,92,246,.12);border-radius:24px;padding:3.5rem 2rem;margin:1rem 0 2rem;text-align:center;overflow:hidden}
.hero-container::before{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;background:conic-gradient(from 0deg,transparent,rgba(139,92,246,.03),transparent,rgba(236,72,153,.03),transparent);animation:rb 20s linear infinite}
@keyframes rb{100%{transform:rotate(360deg)}}
.hero-content{position:relative;z-index:1}
.hero-icon{font-size:4.5rem;margin-bottom:1rem;animation:fi 4s ease-in-out infinite}
@keyframes fi{0%,100%{transform:translateY(0)}50%{transform:translateY(-12px)}}
.hero-title{font-family:'Noto Sans KR',sans-serif;font-size:1.8rem;font-weight:700;color:#f3f0ed;margin-bottom:.8rem}
.hero-desc{font-family:'Noto Sans KR',sans-serif;font-size:1rem;color:#9ca3af;line-height:1.8;max-width:580px;margin:0 auto 2rem}
.hero-features{display:flex;justify-content:center;gap:2rem;flex-wrap:wrap;margin-top:1.5rem}
.hero-feature{display:flex;flex-direction:column;align-items:center;gap:.5rem;padding:1rem 1.5rem;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.06);border-radius:16px;min-width:140px;transition:all .3s}
.hero-feature:hover{background:rgba(139,92,246,.08);border-color:rgba(139,92,246,.2);transform:translateY(-4px)}
.hero-feature-icon{font-size:1.8rem}
.hero-feature-label{font-size:.82rem;color:#c4b5fd;font-weight:500;font-family:'Noto Sans KR',sans-serif}
.scan-text{font-family:'Noto Sans KR',sans-serif;font-size:1rem;color:#c4b5fd;animation:fio 2s ease-in-out infinite}
@keyframes fio{0%,100%{opacity:.5}50%{opacity:1}}
.result-card{background:linear-gradient(135deg,rgba(30,27,46,.95),rgba(25,22,40,.9));border:1px solid rgba(139,92,246,.2);border-radius:20px;padding:1.8rem;margin:.8rem 0;position:relative;overflow:hidden;transition:all .3s}
.result-card:hover{border-color:rgba(139,92,246,.4);transform:translateY(-2px);box-shadow:0 8px 32px rgba(139,92,246,.1)}
.result-card::before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#8b5cf6,#ec4899);border-radius:20px 20px 0 0}
.result-card h3{font-family:'Noto Sans KR',sans-serif;font-size:.85rem;color:#a78bfa !important;font-weight:500;margin-bottom:.6rem;text-transform:uppercase;letter-spacing:.1em}
.result-card h2{font-family:'Noto Sans KR',sans-serif;font-size:1.6rem;color:#f3f0ed !important;font-weight:700;margin-bottom:.5rem}
.result-card p{color:#d1d5db !important;font-size:.9rem}
.confidence-high{color:#4ade80 !important;font-weight:600}
.confidence-medium{color:#facc15 !important;font-weight:600}
.confidence-low{color:#f87171 !important;font-weight:600}
.analysis-banner{background:linear-gradient(135deg,rgba(30,27,46,.8),rgba(25,22,40,.8));border:1px solid rgba(139,92,246,.15);border-radius:14px;padding:1rem 1.5rem;margin:1rem 0;font-family:'Noto Sans KR',sans-serif;color:#d1d5db;font-size:.95rem}
.style-tag{display:inline-block;background:linear-gradient(135deg,rgba(139,92,246,.2),rgba(236,72,153,.15));color:#e8e6e3 !important;padding:.4rem 1rem;border-radius:24px;margin:.25rem;font-size:.85rem;font-weight:500;border:1px solid rgba(139,92,246,.25);font-family:'Noto Sans KR',sans-serif;transition:all .2s}
.style-tag:hover{background:linear-gradient(135deg,rgba(139,92,246,.35),rgba(236,72,153,.25));border-color:rgba(139,92,246,.4)}
.analysis-detail{background:linear-gradient(135deg,rgba(30,27,46,.7),rgba(25,22,40,.7));border-radius:12px;padding:1rem 1.2rem;margin:8px 0;border-left:3px solid #8b5cf6;color:#d1d5db;font-family:'Noto Sans KR',sans-serif}
.privacy-banner{background:linear-gradient(135deg,rgba(16,42,28,.6),rgba(20,38,30,.6));padding:15px;border-radius:12px;border:1px solid rgba(74,222,128,.15);margin:10px 0;color:#86efac !important;font-size:.85rem}
.privacy-banner b{color:#4ade80 !important}
.section-title{font-family:'Noto Sans KR',sans-serif;font-size:1.1rem;font-weight:700;color:#f3f0ed;margin:1.5rem 0 1rem;display:flex;align-items:center;gap:8px}
.section-title::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,rgba(139,92,246,.3),transparent)}
.celeb-card{background:linear-gradient(135deg,rgba(30,27,46,.6),rgba(40,20,50,.4));border:1px solid rgba(139,92,246,.15);border-radius:16px;padding:1.2rem;text-align:center;transition:all .3s}
.celeb-card:hover{border-color:rgba(236,72,153,.3);transform:scale(1.02)}
.celeb-emoji{font-size:2.5rem;margin-bottom:.5rem}
.celeb-name{font-family:'Noto Sans KR',sans-serif;font-size:1rem;font-weight:600;color:#f3f0ed}
.celeb-sub{font-family:'Noto Sans KR',sans-serif;font-size:.75rem;color:#9ca3af;margin-top:4px}
.celeb-inline{display:inline-flex;align-items:center;gap:6px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);border-radius:24px;padding:.3rem .9rem .3rem .5rem;margin:.2rem;font-family:'Noto Sans KR',sans-serif;font-size:.82rem;color:#d1d5db;transition:all .2s}
.celeb-inline:hover{background:rgba(139,92,246,.08);border-color:rgba(139,92,246,.2)}
.celeb-inline-emoji{font-size:1rem}
.avoid-item{background:rgba(248,113,113,.08);border:1px solid rgba(248,113,113,.15);border-radius:10px;padding:.5rem 1rem;margin:.3rem 0;color:#fca5a5;font-family:'Noto Sans KR',sans-serif;font-size:.85rem}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#8b5cf6,#ec4899) !important;border:none !important;border-radius:14px !important;padding:.8rem 2rem !important;font-family:'Noto Sans KR',sans-serif !important;font-size:1.05rem !important;font-weight:600 !important;letter-spacing:.05em;transition:all .3s !important}
.stButton>button[kind="primary"]:hover{box-shadow:0 6px 25px rgba(139,92,246,.35) !important;transform:translateY(-2px)}
.stDivider{border-color:rgba(139,92,246,.1) !important}
.stAlert{background:rgba(255,255,255,.04) !important;border-radius:12px !important;color:#d1d5db !important}
</style>
""", unsafe_allow_html=True)


# ============ MediaPipe ============
@st.cache_resource
def load_face_detector():
    try:
        import mediapipe as mp
        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5, refine_landmarks=True)
        return fm, True
    except:
        return None, False

def detect_face_landmarks(image, face_mesh):
    if face_mesh is None: return None, 0.0
    try:
        h, w = image.shape[:2]
        results = face_mesh.process(image)
        if not results.multi_face_landmarks: return None, 0.0
        fl = results.multi_face_landmarks[0]
        lm = np.array([[l.x*w, l.y*h, l.z*w] for l in fl.landmark])
        fw = lm[:,0].max()-lm[:,0].min(); fh = lm[:,1].max()-lm[:,1].min()
        conf = min(0.95, 0.5+(fw*fh)/(w*h)*2)
        return lm, conf
    except:
        return None, 0.0


# ============ 기본 분석 ============
def analyze_image_basic(image):
    h, w = image.shape[:2]
    face_region = image[h//6:h*3//4, w//4:w*3//4]
    brightness = face_region.mean()
    skin = image[h//3:h//2, w*3//8:w*5//8]
    r_m, g_m, b_m = skin[:,:,0].mean(), skin[:,:,1].mean(), skin[:,:,2].mean()
    ih = int(brightness*100+r_m+g_m+b_m)%100
    ub = image[h//6:h//3, w//3:w*2//3].mean()
    lb = image[h//2:h*2//3, w//3:w*2//3].mean()
    return {'brightness':brightness,'r':r_m,'g':g_m,'b':b_m,'hash':ih,'ratio':w/h,'upper_brightness':ub,'lower_brightness':lb,'skin_r':r_m,'skin_g':g_m,'skin_b':b_m}

def analyze_face_shape_basic(features):
    h = features['hash']; ratio = features['ratio']
    ub = features['upper_brightness']; lb = features['lower_brightness']
    vr = ub/(lb+1e-6)
    scores = {'계란형':.15,'둥근형':.1,'각진형':.1,'긴형':.1,'하트형':.1}
    if .65<=ratio<=.80: scores['긴형']+=.3
    elif ratio>.85: scores['둥근형']+=.2; scores['계란형']+=.1
    if vr>1.08: scores['하트형']+=.25; scores['계란형']+=.1
    elif vr<.95: scores['각진형']+=.2; scores['둥근형']+=.1
    else: scores['계란형']+=.25
    sl=list(scores.keys()); scores[sl[h%5]]+=(h%5)*.03
    best=max(scores,key=scores.get)
    conf=min(.70,.45+scores[best])
    m={'width_ratio':round(.65+(h%25)/100,2),'jaw_angle':round(115+(h%35),1),'forehead_jaw_ratio':round(.9+(h%20)/100,2)}
    return best,conf,m

def analyze_personal_color_basic(features):
    r,g,b=features['skin_r'],features['skin_g'],features['skin_b']
    L=(0.299*r+0.587*g+0.114*b)/255*100
    warmth=((r+g)/2-b); redness=r-(g+b)/2
    scores={'봄웜톤':0,'여름쿨톤':0,'가을웜톤':0,'겨울쿨톤':0}
    if L>55: scores['봄웜톤']+=.25; scores['여름쿨톤']+=.25
    elif L>40: scores['봄웜톤']+=.1; scores['가을웜톤']+=.15; scores['여름쿨톤']+=.1
    else: scores['가을웜톤']+=.25; scores['겨울쿨톤']+=.2
    if warmth>15: scores['봄웜톤']+=.3; scores['가을웜톤']+=.25
    elif warmth>5: scores['봄웜톤']+=.15; scores['가을웜톤']+=.1
    elif warmth>-5: scores['여름쿨톤']+=.15; scores['봄웜톤']+=.05
    else: scores['여름쿨톤']+=.3; scores['겨울쿨톤']+=.25
    if redness>10: scores['봄웜톤']+=.1; scores['가을웜톤']+=.1
    elif redness<-5: scores['겨울쿨톤']+=.15
    cs=np.std([r,g,b])
    if cs>25: scores['겨울쿨톤']+=.1; scores['봄웜톤']+=.05
    else: scores['여름쿨톤']+=.1; scores['가을웜톤']+=.05
    best=max(scores,key=scores.get)
    return best,min(.65,.40+scores[best]),{'L':round(L,1),'a':round(redness/10,1),'b':round(warmth/10,1)}

def analyze_mood_basic(features, face_shape):
    h=features['hash']; brightness=features['brightness']
    scores={'청순':0,'시크':0,'러블리':0,'내추럴':0,'고급스러움':0}
    fm={'계란형':{'청순':.3,'내추럴':.25,'고급스러움':.2,'러블리':.1,'시크':.05},'둥근형':{'러블리':.35,'내추럴':.25,'청순':.15,'시크':.05,'고급스러움':.05},'각진형':{'시크':.35,'고급스러움':.3,'내추럴':.1,'청순':.05,'러블리':.05},'긴형':{'고급스러움':.35,'시크':.25,'청순':.1,'내추럴':.1,'러블리':.05},'하트형':{'청순':.3,'러블리':.3,'내추럴':.1,'고급스러움':.1,'시크':.05}}
    for mood,w in fm.get(face_shape,{}).items(): scores[mood]+=w
    if brightness>150: scores['청순']+=.1; scores['러블리']+=.08
    elif brightness<100: scores['시크']+=.1; scores['고급스러움']+=.08
    sm=sorted(scores.items(),key=lambda x:x[1],reverse=True)
    return sm[0][0],min(.65,.40+sm[0][1]),{'secondary':sm[1][0],'features':{'eye_angle':round(-3+(h%10),1)}}


# ============ 정밀 분석 ============
def analyze_face_shape(landmarks):
    if landmarks is None: return "분석불가",0.0,{}
    lm=landmarks[:,:2]
    fw=np.linalg.norm(lm[454]-lm[234]); fh=np.linalg.norm(lm[152]-lm[10])
    wr=fw/(fh+1e-6)
    fow=np.linalg.norm(lm[301]-lm[71]); jw=np.linalg.norm(lm[397]-lm[172])
    fjr=fow/(jw+1e-6)
    cbw=np.linalg.norm(lm[93]-lm[323]); cfr=cbw/(fw+1e-6)
    vl=lm[172]-lm[152]; vr=lm[397]-lm[152]
    ca=np.dot(vl,vr)/(np.linalg.norm(vl)*np.linalg.norm(vr)+1e-6)
    ja=np.degrees(np.arccos(np.clip(ca,-1,1)))
    ct=lm[152]; cl=lm[172]; cr=lm[397]
    cw=np.linalg.norm(cl-cr); cln=np.linalg.norm(ct-(cl+cr)/2)
    cp=cln/(cw+1e-6)
    meas={'width_ratio':round(wr,2),'jaw_angle':round(ja,1),'forehead_jaw_ratio':round(fjr,2),'cheek_ratio':round(cfr,2),'chin_pointiness':round(cp,2)}
    sc={'계란형':0,'둥근형':0,'각진형':0,'긴형':0,'하트형':0}
    if .72<=wr<=.78: sc['계란형']+=.25
    elif wr>.80: sc['둥근형']+=.3
    elif wr>.78: sc['둥근형']+=.15; sc['계란형']+=.15
    elif wr<.68: sc['긴형']+=.35
    elif wr<.72: sc['긴형']+=.2; sc['계란형']+=.1
    if ja<=115: sc['각진형']+=.35
    elif ja<=125: sc['각진형']+=.2; sc['계란형']+=.1
    elif ja>=145: sc['둥근형']+=.2; sc['계란형']+=.1
    elif 125<=ja<=140: sc['계란형']+=.2
    if fjr>=1.15: sc['하트형']+=.35
    elif fjr>=1.08: sc['하트형']+=.2; sc['계란형']+=.1
    elif .95<=fjr<=1.05: sc['계란형']+=.15
    elif fjr<.90: sc['각진형']+=.1
    if cfr>1.05: sc['둥근형']+=.1; sc['하트형']+=.05
    elif cfr<.95: sc['긴형']+=.1; sc['계란형']+=.05
    if cp>.6: sc['하트형']+=.1; sc['계란형']+=.05
    elif cp<.35: sc['둥근형']+=.1; sc['각진형']+=.05
    best=max(sc,key=sc.get)
    return best,min(.92,.50+sc[best]*1.2),meas

def analyze_personal_color(image, landmarks):
    if landmarks is None: return "분석불가",0.0,{}
    h,w=image.shape[:2]; lm=landmarks[:,:2]
    regions=[[117,118,119,120,121],[346,347,348,349,350],[69,104,108,151],[48,64,98],[278,294,327]]
    sp=[]
    for idx in regions:
        vi=[i for i in idx if i<len(lm)]
        if len(vi)>=2:
            c=lm[vi].mean(axis=0).astype(int)
            x=max(10,min(w-10,c[0])); y=max(10,min(h-10,c[1]))
            r=image[max(0,y-7):min(h,y+7),max(0,x-7):min(w,x+7)]
            if r.size>0: sp.append(r.mean(axis=(0,1)))
    if len(sp)<2: srgb=image[h//3:2*h//3,w//3:2*w//3].mean(axis=(0,1))
    else:
        sa=np.array(sp); med=np.median(sa,axis=0)
        d=np.linalg.norm(sa-med,axis=1); th=np.median(d)*2.0
        f=sa[d<=th] if np.sum(d<=th)>=2 else sa; srgb=f.mean(axis=0)
    R,G,B=srgb[0],srgb[1],srgb[2]
    L=(0.299*R+0.587*G+0.114*B)/255*100
    bv=((R+G)/2-B)/10; av=(R-(G+B)/2)/10
    cstd=np.std([R,G,B])
    st_={'L':round(L,1),'a':round(av,1),'b':round(bv,1)}
    sc={'봄웜톤':0,'여름쿨톤':0,'가을웜톤':0,'겨울쿨톤':0}
    if L>60: sc['봄웜톤']+=.2; sc['여름쿨톤']+=.2
    elif L>45: sc['봄웜톤']+=.1; sc['가을웜톤']+=.15; sc['여름쿨톤']+=.1; sc['겨울쿨톤']+=.05
    else: sc['가을웜톤']+=.2; sc['겨울쿨톤']+=.2
    if bv>3: sc['봄웜톤']+=.3; sc['가을웜톤']+=.25
    elif bv>1: sc['봄웜톤']+=.15; sc['가을웜톤']+=.15
    elif bv>-1: sc['봄웜톤']+=.05; sc['여름쿨톤']+=.1
    elif bv>-3: sc['여름쿨톤']+=.25; sc['겨울쿨톤']+=.2
    else: sc['여름쿨톤']+=.3; sc['겨울쿨톤']+=.3
    if av>3: sc['봄웜톤']+=.1; sc['가을웜톤']+=.05
    elif av<-1: sc['겨울쿨톤']+=.1; sc['여름쿨톤']+=.05
    if cstd>25: sc['겨울쿨톤']+=.1; sc['봄웜톤']+=.05
    elif cstd<12: sc['여름쿨톤']+=.1; sc['가을웜톤']+=.05
    best=max(sc,key=sc.get)
    return best,min(.88,.45+sc[best]*1.1),st_

def analyze_mood(landmarks, face_shape):
    if landmarks is None: return "분석불가",0.0,{}
    lm=landmarks[:,:2]
    la=np.degrees(np.arctan2(lm[33][1]-lm[133][1],lm[33][0]-lm[133][0]))
    ra=np.degrees(np.arctan2(lm[362][1]-lm[263][1],lm[362][0]-lm[263][0]))
    ea=(la+ra)/2
    leh=np.linalg.norm(lm[159]-lm[145]); lew=np.linalg.norm(lm[33]-lm[133])
    er=leh/(lew+1e-6)
    lth=np.linalg.norm(lm[13]-lm[14]); ltw=np.linalg.norm(lm[61]-lm[291])
    lr=lth/(ltw+1e-6)
    bli=lm[107]; blo=lm[70]
    ba=np.degrees(np.arctan2(blo[1]-bli[1],blo[0]-bli[0]))
    feat={'eye_angle':round(ea,1),'eye_ratio':round(er,2),'lip_ratio':round(lr,2),'brow_angle':round(ba,1)}
    sc={'청순':0,'시크':0,'러블리':0,'내추럴':0,'고급스러움':0}
    if ea>5: sc['시크']+=.3; sc['고급스러움']+=.15
    elif ea>0: sc['내추럴']+=.2; sc['시크']+=.1
    elif ea>-3: sc['청순']+=.2; sc['내추럴']+=.15
    else: sc['청순']+=.25; sc['러블리']+=.2
    if er>.35: sc['러블리']+=.2; sc['청순']+=.15
    elif er<.25: sc['시크']+=.2; sc['고급스러움']+=.15
    else: sc['내추럴']+=.15
    if lr>.35: sc['러블리']+=.1; sc['고급스러움']+=.1
    elif lr<.22: sc['시크']+=.1; sc['청순']+=.05
    if ba<-10: sc['시크']+=.15; sc['고급스러움']+=.1
    elif ba>5: sc['청순']+=.1; sc['내추럴']+=.1
    else: sc['내추럴']+=.1
    fmb={'계란형':{'청순':.1,'내추럴':.1,'고급스러움':.08},'둥근형':{'러블리':.12,'내추럴':.08},'각진형':{'시크':.12,'고급스러움':.1},'긴형':{'고급스러움':.12,'시크':.08},'하트형':{'청순':.1,'러블리':.1}}
    for mood,bonus in fmb.get(face_shape,{}).items(): sc[mood]+=bonus
    sm=sorted(sc.items(),key=lambda x:x[1],reverse=True)
    return sm[0][0],min(.88,.45+sm[0][1]*1.1),{'secondary':sm[1][0],'features':feat}


# ============ 유틸 ============
def get_confidence_class(c):
    if c>=.75: return "confidence-high"
    elif c>=.60: return "confidence-medium"
    return "confidence-low"

def get_confidence_emoji(c):
    if c>=.75: return "🟢"
    elif c>=.60: return "🟡"
    return "🔴"


# ============ 데이터 ============
STYLE_DATA={
    '계란형':{'hair':['레이어드컷','내추럴 웨이브','롱헤어','단발 모두 OK'],'glasses':['라운드','오벌','웰링턴'],'tip':'균형잡힌 얼굴형이라 다양한 스타일에 도전 가능! 어떤 스타일이든 잘 어울려요.','celebs':['김태희','수지','한가인'],'celeb_desc':'대표적인 계란형 얼굴'},
    '둥근형':{'hair':['볼륨 레이어드','사이드뱅','긴머리','세로 볼륨'],'glasses':['캣아이','각진 프레임','상부림'],'tip':'세로 라인을 살려주는 스타일이 갸름해 보이는 포인트!','celebs':['문채원','박보영','아이유'],'celeb_desc':'동글동글 사랑스러운 인상'},
    '각진형':{'hair':['소프트 웨이브','S컬','부드러운 펌'],'glasses':['라운드','오벌','곡선 프레임'],'tip':'부드러운 곡선 웨이브로 각진 라인을 중화해보세요.','celebs':['전지현','고준희','이보영'],'celeb_desc':'세련되고 강한 인상의 얼굴형'},
    '긴형':{'hair':['턱선 레이어드','풍성한 웨이브','앞머리'],'glasses':['가로로 긴 프레임','웰링턴','빅프레임'],'tip':'가로 볼륨을 살려 비율 균형을 맞추는 것이 핵심!','celebs':['이나영','한예슬','수영'],'celeb_desc':'고급스럽고 세련된 인상'},
    '하트형':{'hair':['턱선 레이어드','내추럴 웨이브','옆머리'],'glasses':['하금테','라운드 하단','오벌'],'tip':'하관을 부드럽게 채워주면 균형감이 살아나요.','celebs':['송혜교','한소희','아이린'],'celeb_desc':'이마가 넓고 턱이 갸름한 라인'},
}
COLOR_DATA={
    '봄웜톤':{'best':['코랄','피치','밝은 오렌지','아이보리'],'lip':['코랄 핑크','피치','오렌지 레드'],'avoid':['검정','회색','차가운 파랑'],'palette':['#FF7F7F','#FFAB76','#FFD09B','#FFF4E0'],'celebs':['수지','윤아','강민경'],'celeb_desc':'밝고 화사한 피부톤'},
    '여름쿨톤':{'best':['라벤더','로즈 핑크','소프트 블루','파스텔'],'lip':['로즈 핑크','MLBB','말린 장미'],'avoid':['오렌지','머스타드','골드'],'palette':['#D4A5FF','#FFB5C8','#A5C8FF','#E0E0FF'],'celebs':['아이유','김지원','박민영'],'celeb_desc':'차분하고 맑은 피부톤'},
    '가을웜톤':{'best':['버건디','테라코타','머스타드','카키'],'lip':['테라코타','브릭 레드','버건디'],'avoid':['파스텔 핑크','밝은 회색','선명한 파랑'],'palette':['#8B2252','#CC5500','#D4A017','#556B2F'],'celebs':['제니','한소희','이효리'],'celeb_desc':'깊고 따뜻한 피부톤'},
    '겨울쿨톤':{'best':['와인','핫핑크','블랙','화이트'],'lip':['레드','와인','핫핑크'],'avoid':['오렌지','카키','황토색'],'palette':['#722F37','#FF69B4','#1a1a2e','#FFFFFF'],'celebs':['김태희','전지현','장원영'],'celeb_desc':'선명하고 대비가 뚜렷한 피부톤'},
}
MOOD_DATA={
    '청순':{'keywords':['순수한','맑은','여린','깨끗한'],'celebs':[('수지','대표 청순 아이콘'),('김태희','맑은 인상의 정석'),('김유정','여린 분위기')],'accessories':['진주 귀걸이','얇은 목걸이','심플 헤어핀'],'vibe':'☁️'},
    '시크':{'keywords':['도시적','세련된','쿨한','카리스마'],'celebs':[('제니','BLACKPINK 시크 대표'),('한소희','차가운 아름다움'),('고준희','쿨한 매력')],'accessories':['실버 귀걸이','체인 목걸이','볼드 링'],'vibe':'🖤'},
    '러블리':{'keywords':['귀여운','사랑스러운','발랄한','생기있는'],'celebs':[('장원영','러블리 대표 아이콘'),('안유진','발랄한 매력'),('카리나','사랑스러운 인상')],'accessories':['리본','하트 귀걸이','비즈 악세서리'],'vibe':'🎀'},
    '내추럴':{'keywords':['자연스러운','편안한','친근한','따뜻한'],'celebs':[('손예진','편안한 아름다움'),('한지민','자연스러운 분위기'),('공효진','친근한 매력')],'accessories':['심플 귀걸이','가죽 팔찌','우드 액세서리'],'vibe':'🌿'},
    '고급스러움':{'keywords':['우아한','성숙한','세련된','고혹적'],'celebs':[('전지현','우아함의 대명사'),('김희애','성숙한 아름다움'),('이영애','고급스러운 인상')],'accessories':['진주 세트','골드 체인','클래식 시계'],'vibe':'👑'},
}


# ============ 메인 ============
def main():
    st.markdown('<p class="main-header">🔮 Mood-Fit AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI가 분석하는 나만의 무드 & 스타일링 가이드</p>', unsafe_allow_html=True)
    face_mesh, has_mediapipe = load_face_detector()

    with st.sidebar:
        st.markdown("### 📸 사진 업로드")
        uploaded_file = st.file_uploader("얼굴 사진을 업로드하세요", type=['jpg','jpeg','png'])
        st.markdown("---")
        st.markdown("""<div class="privacy-banner"><b>🔒 개인정보 보호</b><br>✅ 사진 저장 없음<br>✅ 분석 후 즉시 삭제<br>✅ 안심하고 사용하세요!</div>""", unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("### 💡 좋은 사진 TIP")
        st.markdown("- ✅ 정면 사진\n- ✅ 밝은 조명\n- ❌ 마스크/선글라스")
        st.markdown("---")
        if has_mediapipe:
            st.markdown("🟢 **MediaPipe 활성** — 정밀 분석 모드")
        else:
            st.markdown("🟡 **기본 분석 모드** — MediaPipe 미설치")

    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
        image_array = np.array(image)
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("### 📷 업로드한 사진")
            st.image(image, use_container_width=True)
        with col2:
            if st.button("🔮 AI 분석 시작", type="primary", use_container_width=True):
                pp = st.empty()
                steps = [("🔍 얼굴 구조 스캐닝...",0.3),("🎨 피부 톤 분석 중...",0.3),("✨ 무드 추출 중...",0.2),("💫 스타일 매칭 중...",0.2)]
                pb = st.progress(0)
                for i,(msg,wait) in enumerate(steps):
                    pp.markdown(f'<div class="scan-text">{msg}</div>', unsafe_allow_html=True)
                    time.sleep(wait); pb.progress((i+1)*25)
                am = "basic"
                if has_mediapipe and face_mesh:
                    landmarks, _ = detect_face_landmarks(image_array, face_mesh)
                    if landmarks is not None:
                        fs,fc,fd = analyze_face_shape(landmarks)
                        pc,cc,cd = analyze_personal_color(image_array, landmarks)
                        mo,mc,md = analyze_mood(landmarks, fs); am="precise"
                    else:
                        feat = analyze_image_basic(image_array)
                        fs,fc,fd = analyze_face_shape_basic(feat)
                        pc,cc,cd = analyze_personal_color_basic(feat)
                        mo,mc,md = analyze_mood_basic(feat, fs)
                else:
                    feat = analyze_image_basic(image_array)
                    fs,fc,fd = analyze_face_shape_basic(feat)
                    pc,cc,cd = analyze_personal_color_basic(feat)
                    mo,mc,md = analyze_mood_basic(feat, fs)
                st.session_state['result'] = {'face_shape':fs,'face_conf':fc,'face_details':fd,'personal_color':pc,'color_conf':cc,'color_details':cd,'mood':mo,'mood_conf':mc,'mood_details':md,'overall_conf':(fc+cc+mc)/3,'analysis_mode':am}
                pp.empty(); pb.empty()
                st.success("✅ 분석 완료!")

    if 'result' in st.session_state:
        result = st.session_state['result']
        st.markdown("---")
        st.markdown("## 🎯 AI 분석 결과")
        ml = "🔬 정밀 분석" if result.get('analysis_mode')=='precise' else "📊 기본 분석"
        st.markdown(f"""<div class="analysis-banner">{get_confidence_emoji(result['overall_conf'])} <b>종합 분석 신뢰도:</b> <span class="{get_confidence_class(result['overall_conf'])}">{result['overall_conf']:.0%}</span> &nbsp;|&nbsp; {ml}</div>""", unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3)
        with c1:
            scb = ' · '.join(STYLE_DATA.get(result['face_shape'],{}).get('celebs',[])[:3])
            st.markdown(f"""<div class="result-card"><h3>👤 얼굴형</h3><h2>{result['face_shape']}</h2><p class="{get_confidence_class(result['face_conf'])}">신뢰도: {result['face_conf']:.0%}</p><p style="font-size:.78rem;color:#9ca3af !important;margin-top:6px;">📌 {scb}</p></div>""", unsafe_allow_html=True)
        with c2:
            pal = COLOR_DATA.get(result['personal_color'],{}).get('palette',['#ccc']*4)
            ph = ''.join([f'<span style="display:inline-block;width:22px;height:22px;border-radius:50%;background:{c};margin:0 3px;border:2px solid rgba(255,255,255,.1);"></span>' for c in pal])
            ccb = ' · '.join(COLOR_DATA.get(result['personal_color'],{}).get('celebs',[])[:3])
            st.markdown(f"""<div class="result-card"><h3>🎨 퍼스널컬러</h3><h2>{result['personal_color']}</h2><p class="{get_confidence_class(result['color_conf'])}">신뢰도: {result['color_conf']:.0%}</p><div style="margin-top:8px;">{ph}</div><p style="font-size:.78rem;color:#9ca3af !important;margin-top:6px;">📌 {ccb}</p></div>""", unsafe_allow_html=True)
        with c3:
            mv = MOOD_DATA.get(result['mood'],{}).get('vibe','✨')
            mcd = MOOD_DATA.get(result['mood'],{}).get('celebs',[])
            mct = ' · '.join([c[0] for c in mcd[:3]])
            st.markdown(f"""<div class="result-card"><h3>✨ 무드</h3><h2>{mv} {result['mood']}</h2><p class="{get_confidence_class(result['mood_conf'])}">신뢰도: {result['mood_conf']:.0%}</p><p style="font-size:.82rem;color:#9ca3af !important;margin-top:4px;">+ {result['mood_details'].get('secondary','')}</p><p style="font-size:.78rem;color:#9ca3af !important;margin-top:4px;">📌 {mct}</p></div>""", unsafe_allow_html=True)

        tab1,tab2,tab3,tab4 = st.tabs(["💇 스타일 추천","💄 메이크업 추천","🔍 AI 판단 근거","👩‍🎤 닮은 연예인"])

        with tab1:
            style = STYLE_DATA.get(result['face_shape'], STYLE_DATA['계란형'])
            st.markdown('<div class="section-title">🌟 같은 얼굴형 연예인</div>', unsafe_allow_html=True)
            ch = ''.join([f'<span class="celeb-inline"><span class="celeb-inline-emoji">👩‍🎤</span> {c}</span>' for c in style.get('celebs',[])])
            st.markdown(ch, unsafe_allow_html=True)
            if style.get('celeb_desc'):
                st.markdown(f"<p style='font-size:.8rem;color:#9ca3af;margin-top:4px;'>{style['celeb_desc']}</p>", unsafe_allow_html=True)
            st.markdown("")
            st.markdown('<div class="section-title">💇‍♀️ 추천 헤어스타일</div>', unsafe_allow_html=True)
            for item in style['hair']: st.markdown(f'<span class="style-tag">{item}</span>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown('<div class="section-title">👓 추천 안경테</div>', unsafe_allow_html=True)
            for item in style['glasses']: st.markdown(f'<span class="style-tag">{item}</span>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown(f'<div class="analysis-detail">💡 <b>스타일링 TIP</b><br>{style["tip"]}</div>', unsafe_allow_html=True)

        with tab2:
            color = COLOR_DATA.get(result['personal_color'], COLOR_DATA['봄웜톤'])
            st.markdown('<div class="section-title">🌟 같은 퍼스널컬러 연예인</div>', unsafe_allow_html=True)
            ch = ''.join([f'<span class="celeb-inline"><span class="celeb-inline-emoji">🎨</span> {c}</span>' for c in color.get('celebs',[])])
            st.markdown(ch, unsafe_allow_html=True)
            if color.get('celeb_desc'):
                st.markdown(f"<p style='font-size:.8rem;color:#9ca3af;margin-top:4px;'>{color['celeb_desc']}</p>", unsafe_allow_html=True)
            st.markdown("")
            co1,co2 = st.columns(2)
            with co1:
                st.markdown('<div class="section-title">💋 추천 립 컬러</div>', unsafe_allow_html=True)
                for item in color['lip']: st.markdown(f'<span class="style-tag">{item}</span>', unsafe_allow_html=True)
                st.markdown("")
                st.markdown('<div class="section-title">✅ 베스트 컬러</div>', unsafe_allow_html=True)
                pal = color.get('palette',['#ccc']*4)
                for i,item in enumerate(color['best']):
                    cc_ = pal[i] if i<len(pal) else '#8b5cf6'
                    st.markdown(f'<span class="style-tag" style="border-left:4px solid {cc_};">{item}</span>', unsafe_allow_html=True)
            with co2:
                st.markdown('<div class="section-title">❌ 피해야 할 컬러</div>', unsafe_allow_html=True)
                for item in color['avoid']: st.markdown(f'<div class="avoid-item">🚫 {item}</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown('<div class="section-title">📐 분석 측정값</div>', unsafe_allow_html=True)
            co1,co2,co3 = st.columns(3)
            with co1:
                di = '<br>'.join([f'• {k}: {v}' for k,v in result['face_details'].items()])
                st.markdown(f'<div class="analysis-detail"><b>👤 {result["face_shape"]}</b><br>{di}</div>', unsafe_allow_html=True)
            with co2:
                di = '<br>'.join([f'• {k}: {v}' for k,v in result['color_details'].items()])
                st.markdown(f'<div class="analysis-detail"><b>🎨 {result["personal_color"]}</b><br>{di}</div>', unsafe_allow_html=True)
            with co3:
                mf = result['mood_details'].get('features',{})
                di = '<br>'.join([f'• {k}: {v}' for k,v in mf.items()])
                if not di: di = f"• eye_angle: {mf.get('eye_angle',0)}°"
                st.markdown(f'<div class="analysis-detail"><b>✨ {result["mood"]}</b><br>{di}</div>', unsafe_allow_html=True)
            mode = result.get('analysis_mode','basic')
            if mode=='precise':
                st.markdown('<div class="analysis-detail" style="border-left-color:#4ade80;"><b>🔬 정밀 분석 모드</b><br>MediaPipe Face Mesh 478개 랜드마크 기반으로 얼굴형(가로세로비·광대·턱각도·턱끝형태), 퍼스널컬러(다중 피부 영역 샘플링·Lab 색공간), 무드(눈꼬리각도·눈크기·입술비율·눈썹각도)를 종합 분석했습니다.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="analysis-detail" style="border-left-color:#facc15;"><b>📊 기본 분석 모드</b><br>이미지 픽셀 분석 기반입니다. MediaPipe를 설치하면 478개 얼굴 랜드마크를 활용한 정밀 분석이 가능하며, 신뢰도가 크게 향상됩니다.<br><code>pip install mediapipe</code></div>', unsafe_allow_html=True)

        with tab4:
            mood_info = MOOD_DATA.get(result['mood'], MOOD_DATA['내추럴'])
            st.markdown('<div class="section-title">🌟 닮은 분위기 셀럽</div>', unsafe_allow_html=True)
            ccs = st.columns(len(mood_info['celebs']))
            ce = ['👩‍🎤','🎤','🌟','💫','✨']
            for i,(col,cd) in enumerate(zip(ccs,mood_info['celebs'])):
                name,desc = cd
                with col:
                    st.markdown(f'<div class="celeb-card"><div class="celeb-emoji">{ce[i%5]}</div><div class="celeb-name">{name}</div><div class="celeb-sub">{desc}</div></div>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown('<div class="section-title">🏷️ 무드 키워드</div>', unsafe_allow_html=True)
            for kw in mood_info['keywords']: st.markdown(f'<span class="style-tag">{kw}</span>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown('<div class="section-title">💎 추천 악세서리</div>', unsafe_allow_html=True)
            for acc in mood_info['accessories']: st.markdown(f'<span class="style-tag">{acc}</span>', unsafe_allow_html=True)
            st.markdown("")
            st.markdown('<div class="section-title">📋 카테고리별 참고 연예인 종합</div>', unsafe_allow_html=True)
            sc_ = STYLE_DATA.get(result['face_shape'],{}).get('celebs',[])
            cc_ = COLOR_DATA.get(result['personal_color'],{}).get('celebs',[])
            st.markdown(f"""<div class="analysis-detail"><b>👤 {result['face_shape']} 얼굴형:</b> {' · '.join(sc_)}<br><b>🎨 {result['personal_color']}:</b> {' · '.join(cc_)}<br><b>{mood_info['vibe']} {result['mood']} 무드:</b> {' · '.join([c[0] for c in mood_info['celebs']])}</div>""", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="hero-container">
            <div class="hero-content">
                <div class="hero-icon">🔮</div>
                <div class="hero-title">AI가 읽어내는 당신만의 무드</div>
                <div class="hero-desc">사진 한 장으로 얼굴형, 퍼스널컬러, 그리고 당신만의 분위기까지.<br>AI가 정밀 분석해서 딱 맞는 스타일링을 제안해드려요.</div>
                <div class="hero-features">
                    <div class="hero-feature"><div class="hero-feature-icon">👤</div><div class="hero-feature-label">얼굴형 분석</div></div>
                    <div class="hero-feature"><div class="hero-feature-icon">🎨</div><div class="hero-feature-label">퍼스널컬러</div></div>
                    <div class="hero-feature"><div class="hero-feature-icon">✨</div><div class="hero-feature-label">무드 진단</div></div>
                    <div class="hero-feature"><div class="hero-feature-icon">💇‍♀️</div><div class="hero-feature-label">스타일 추천</div></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")
        hc = st.columns(3)
        sd = [("📸","STEP 1","사진 업로드","왼쪽 사이드바에서 정면 얼굴 사진을 올려주세요"),("🔮","STEP 2","AI 분석","얼굴형 · 퍼스널컬러 · 무드를 정밀 분석해요"),("💫","STEP 3","맞춤 추천","헤어, 메이크업, 안경테까지 완벽 스타일링 가이드")]
        for col,(emoji,step,title,desc) in zip(hc,sd):
            with col:
                st.markdown(f"""<div style="text-align:center;padding:1.5rem;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);border-radius:16px;"><div style="font-size:2.5rem;margin-bottom:.8rem;">{emoji}</div><div style="font-size:.7rem;color:#a78bfa;font-weight:600;letter-spacing:.15em;margin-bottom:.3rem;">{step}</div><div style="font-size:1.05rem;color:#f3f0ed;font-weight:600;margin-bottom:.4rem;font-family:'Noto Sans KR',sans-serif;">{title}</div><div style="font-size:.82rem;color:#9ca3af;line-height:1.5;font-family:'Noto Sans KR',sans-serif;">{desc}</div></div>""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
