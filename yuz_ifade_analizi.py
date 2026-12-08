import cv2
import mediapipe as mp
import numpy as np
import time
import platform
from pathlib import Path

model = Path.home() / 'GoruntuIsleme/face_landmarker.task'
if not model.is_file():
    raise FileNotFoundError(f'Yuz modeli bulunamadi: {model}')
vision = mp.tasks.vision
ayar = vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
    running_mode=vision.RunningMode.VIDEO,
    output_face_blendshapes=True, num_faces=1)

def kamera_ac():
    sistem = platform.system()
    if sistem == 'Darwin':
        arka_uclar = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    elif sistem == 'Windows':
        arka_uclar = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        arka_uclar = [cv2.CAP_ANY]
    for arka_uc in arka_uclar:
        k = cv2.VideoCapture(0, arka_uc)
        if k.isOpened():
            return k
        k.release()
    raise RuntimeError('Kamera acilamadi; izinleri kontrol edin.')

W, H, PANEL = 900, 650, 350
font = cv2.FONT_HERSHEY_SIMPLEX
renkler = {'GULUMSEME': (40,220,80), 'KAHKAHA BENZERI': (0,220,255),
           'UZGUN IFADE': (255,150,70), 'KIZGIN IFADE': (50,50,255),
           'SASKIN IFADE': (220,100,255), 'NOTR': (200,200,200),
           'YUZ BULUNAMADI': (120,120,120)}

def yazi(img, metin, x, y, boyut=.6, renk=(255,255,255), kalinlik=1):
    cv2.putText(img, metin, (x,y), font, boyut, renk, kalinlik, cv2.LINE_AA)

def ort(veri, *isimler):
    return sum(veri.get(i,0) for i in isimler) / len(isimler)

def grafik(img, isim, deger, y, renk):
    deger = float(np.clip(deger,0,1))
    x, g = W+25, PANEL-50
    yazi(img, f'{isim}: {deger*100:.0f}%', x,y,.55)
    cv2.rectangle(img,(x,y+12),(x+g,y+27),(55,55,65),-1)
    if deger > 0:
        cv2.rectangle(img,(x,y+12),(x+int(g*deger),y+27),renk,-1)

kamera = None
nokta_goster = True
yumusak = {}
aktif = aday = 'YUZ BULUNAMADI'
aday_zaman = onceki_zaman = time.monotonic()
son_ts = -1
fps = 0
try:
    with vision.FaceLandmarker.create_from_options(ayar) as tanima:
        kamera = kamera_ac()
        while True:
            ok,kare = kamera.read()
            if not ok:
                print('Kamera goruntusu alinamadi.'); break
            kare = cv2.resize(cv2.flip(kare,1),(W,H))
            rgb = cv2.cvtColor(kare,cv2.COLOR_BGR2RGB)
            resim = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            simdi = time.monotonic()
            ts = max(son_ts+1,int(simdi*1000)); son_ts = ts
            sonuc = tanima.detect_for_video(resim,ts)
            fps = .9*fps + .1/max(simdi-onceki_zaman,.001)
            onceki_zaman = simdi
            ekran = np.full((H,W+PANEL,3),(28,25,23),np.uint8)
            ekran[:,:W] = kare
            gul = agiz = uzgun = kas = genis = kapali = 0.
            adet = 0
            if sonuc.face_landmarks and sonuc.face_blendshapes:
                veri = {k.category_name:k.score
                        for k in sonuc.face_blendshapes[0]}
                for isim,deger in veri.items():
                    yumusak[isim] = .65*yumusak.get(isim,deger)+.35*deger
                gul = ort(yumusak,'mouthSmileLeft','mouthSmileRight')
                agiz = yumusak.get('jawOpen',0)
                uzgun = (.65*ort(yumusak,'mouthFrownLeft','mouthFrownRight')
                         + .35*yumusak.get('browInnerUp',0))
                kas = ort(yumusak,'browDownLeft','browDownRight')
                genis = ort(yumusak,'eyeWideLeft','eyeWideRight')
                kapali = ort(yumusak,'eyeBlinkLeft','eyeBlinkRight')
                if gul > .50 and agiz > .35: ifade = 'KAHKAHA BENZERI'
                elif gul > .40: ifade = 'GULUMSEME'
                elif agiz > .35 and genis > .20: ifade = 'SASKIN IFADE'
                elif kas > .45 and gul < .20: ifade = 'KIZGIN IFADE'
                elif uzgun > .22 and gul < .20: ifade = 'UZGUN IFADE'
                else: ifade = 'NOTR'
                if ifade != aday:
                    aday,aday_zaman = ifade,simdi
                elif simdi-aday_zaman >= .25:
                    aktif = aday
                noktalar = [(int(np.clip(n.x*W,0,W-1)),
                             int(np.clip(n.y*H,0,H-1)))
                            for n in sonuc.face_landmarks[0]]
                adet = len(noktalar)
                if nokta_goster:
                    for p in noktalar:
                        cv2.circle(ekran,p,1,(0,255,160),-1)
                xs,ys = zip(*noktalar)
                x1,y1 = max(0,min(xs)-20),max(0,min(ys)-20)
                x2,y2 = min(W-1,max(xs)+20),min(H-1,max(ys)+20)
                cv2.rectangle(ekran,(x1,y1),(x2,y2),renkler[aktif],2)
                yazi(ekran,aktif,x1,max(90,y1-15),.8,renkler[aktif],2)
                if kapali > .65:
                    yazi(ekran,'GOZLER KAPALI',25,H-30,.8,(0,220,255),2)
            else:
                aktif = aday = 'YUZ BULUNAMADI'
                aday_zaman = simdi; yumusak.clear()
            cv2.rectangle(ekran,(0,0),(W,65),(20,20,25),-1)
            yazi(ekran,'AI FACE ANALYZER PRO',20,42,1.,kalinlik=2)
            yazi(ekran,f'FPS: {fps:.0f}',W-135,40,.65,(0,255,150))
            yazi(ekran,'CANLI YUZ ANALIZI',W+20,40,.75,kalinlik=2)
            cv2.rectangle(ekran,(W+15,65),(W+PANEL-15,130),renkler[aktif],-1)
            yazi(ekran,aktif,W+25,105,.65,(0,0,0),2)
            grafik(ekran,'Gulumseme',gul,165,(50,220,80))
            grafik(ekran,'Agiz acikligi',agiz,235,(0,220,255))
            grafik(ekran,'Uzgun ifade benzerligi',uzgun,305,(255,150,50))
            grafik(ekran,'Kas catma',kas,375,(50,50,255))
            grafik(ekran,'Goz genisligi',genis,445,(220,100,255))
            grafik(ekran,'Goz kapatma',kapali,515,(255,200,50))
            yazi(ekran,f'{adet} NOKTA | 52 YUZ HAREKETI',W+20,575,.45)
            yazi(ekran,'M: Noktalar | Q: Cikis',W+20,610,.55,(0,220,255))
            cv2.imshow('AI FACE ANALYZER PRO',ekran)
            tus = cv2.waitKey(1)&0xff
            if tus in (ord('q'),27): break
            if tus == ord('m'): nokta_goster = not nokta_goster
finally:
    if kamera is not None: kamera.release()
    cv2.destroyAllWindows()
