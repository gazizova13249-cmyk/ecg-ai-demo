import io,json
from pathlib import Path
import numpy as np, streamlit as st, torch
from torch import nn
from torchvision import models,transforms
from PIL import Image
import matplotlib.cm as cm
import matplotlib

CLASSES=["NORM","MI","STTC","CD","HYP"]
RU={"NORM":"Нормальная ЭКГ (NORM)","MI":"Изменения, относимые к инфаркту миокарда (MI)",
"STTC":"Изменения ST-T (STTC)","CD":"Нарушения проводимости (CD)","HYP":"Гипертрофические изменения (HYP)"}
SIZE=224; MEAN=[.485,.456,.406]; STD=[.229,.224,.225]
st.set_page_config(page_title="ECG AI Research Demo",page_icon="🫀",layout="wide")
st.title("🫀 ECG AI — Explainable 5-Class Research Demo")
st.caption("ResNet18 • multi-label • Grad-CAM • калибровка • оценка неопределённости • отчёт")
st.warning("Исследовательский прототип, не медицинское изделие. Не используйте результат для самостоятельной диагностики или лечебных решений. Заключение должен оценить медицинский специалист.")

@st.cache_resource
def load_model(path,mtime):
 ck=torch.load(path,map_location="cpu",weights_only=False)
 if ck.get("architecture")!="resnet18" or ck.get("classes")!=CLASSES: raise ValueError("Несовместимый checkpoint")
 m=models.resnet18(weights=None); m.fc=nn.Linear(m.fc.in_features,5); m.load_state_dict(ck["state_dict"]); return m.eval()

def prep(im):
 im=im.convert("RGB"); w,h=im.size; s=min(SIZE/w,SIZE/h); nw,nh=max(1,round(w*s)),max(1,round(h*s))
 canvas=Image.new("RGB",(SIZE,SIZE),(255,253,253)); im=im.resize((nw,nh),Image.Resampling.BILINEAR)
 canvas.paste(im,((SIZE-nw)//2,(SIZE-nh)//2))
 return transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])(canvas).unsqueeze(0)

def get_cam(m,x,idx):
 acts,grads={},{}; layer=m.layer4[-1]
 h1=layer.register_forward_hook(lambda mod,inp,out:acts.setdefault("v",out))
 def backward(mod,gin,gout): grads["v"]=gout[0]
 h2=layer.register_full_backward_hook(backward)
 m.zero_grad(set_to_none=True); logits=m(x); logits[0,idx].backward()
 weights=grads["v"].mean((2,3),keepdim=True)
 cam=torch.relu((weights*acts["v"]).sum(1,keepdim=True))
 cam=torch.nn.functional.interpolate(cam,size=(SIZE,SIZE),mode="bilinear",align_corners=False)[0,0].detach().numpy()
 cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8); h1.remove(); h2.remove()
 return cam,logits.detach()[0].numpy()

def overlay(im,cam):
 im=im.convert("RGB").resize((SIZE,SIZE))
 cmap = matplotlib.colormaps.get_cmap("jet")
 heat=Image.fromarray((cmap(cam)[:,:,:3]*255).astype("uint8"))
 return Image.blend(im,heat,.32)

st.sidebar.header("Настройки")
checkpoint=st.sidebar.text_input("Checkpoint","best_model_5class_finetuned.pt")
calfile=st.sidebar.text_input("Калибровка (необязательно)","calibration.json")
default_th=st.sidebar.slider("Порог без калибровки",.05,.95,.50,.01)
up=st.file_uploader("Загрузите изображение ЭКГ",type=["png","jpg","jpeg"])
if up:
 original=Image.open(up).convert("RGB"); st.image(original,caption="Входное изображение",use_container_width=True)
 if st.button("Выполнить анализ",type="primary"):
  if not Path(checkpoint).is_file(): st.error("Checkpoint не найден"); st.stop()
  model=load_model(checkpoint,Path(checkpoint).stat().st_mtime); x=prep(original)
  with torch.no_grad(): raw_logits=model(x)[0].numpy()
  raw=1/(1+np.exp(-np.clip(raw_logits,-40,40)))
  probs=raw.copy(); thresholds={c:default_th for c in CLASSES}
  if Path(calfile).is_file():
   cal=json.loads(Path(calfile).read_text(encoding="utf-8"))
   if cal.get("classes")==CLASSES:
    for i,c in enumerate(CLASSES):
     item=cal["per_class"].get(c,{}); t=float(item.get("temperature",1))
     probs[i]=1/(1+np.exp(-np.clip(raw_logits[i]/t,-40,40)))
     thresholds[c]=float(item.get("threshold",default_th))
  selected=[c for i,c in enumerate(CLASSES) if probs[i]>=thresholds[c]]
  idx=int(np.argmax(probs)); cam,_=get_cam(model,x,idx)
  st.subheader("Результаты модели"); cols=st.columns(5)
  for i,c in enumerate(CLASSES):
   with cols[i]:
    st.metric(c,f"{probs[i]*100:.1f}%"); st.caption(f"Порог {thresholds[c]*100:.0f}%")
    st.progress(float(np.clip(probs[i],0,1)))
  p=np.clip(probs,1e-7,1-1e-7); ent=float(np.mean(-(p*np.log(p)+(1-p)*np.log(1-p))/np.log(2)))
  a,b=st.columns(2); a.metric("Средняя бинарная энтропия",f"{ent:.3f} / 1.000"); b.metric("Выходов выше порога",str(len(selected)))
  st.caption("Энтропия — вспомогательный математический индикатор неопределённости выходов, не вероятность ошибки и не клиническая уверенность.")
  st.subheader("Grad-CAM — карта активаций")
  pic=overlay(original,cam); st.image(pic,caption="Карта активаций модели, не медицинская локализация патологии.",use_container_width=True)
  if selected:
   summary="Выходы модели превысили пороги: "+", ".join(selected)+". Это классификация изображения, а не подтверждённый диагноз."
   for c in selected: st.write(f"- {RU[c]} — {probs[CLASSES.index(c)]*100:.1f}%")
  else: summary="Ни один выход не превысил порог. Это НЕ исключает патологию."
  st.info(summary)
  st.error("Предупреждение: ИИ может ошибаться, пропускать изменения или реагировать на артефакты изображения. Результат не является диагнозом и должен быть проверен квалифицированным медицинским специалистом.")
  report={"model":"ResNet18 ECG 5-class research prototype","scores":{c:{"score":float(probs[i]),"threshold":float(thresholds[c]),"above_threshold":bool(probs[i]>=thresholds[c])} for i,c in enumerate(CLASSES)},
  "mean_binary_entropy":ent,"selected_classes":selected,"machine_summary":summary,
  "limitations":["Grad-CAM is not clinical localization.","Scores are not clinical diagnostic probabilities.","No output above threshold does not rule out disease.","Not validated for clinical use."]}
  st.download_button("Скачать JSON-отчёт",json.dumps(report,ensure_ascii=False,indent=2),file_name="ecg_ai_report.json",mime="application/json")
  buf=io.BytesIO(); pic.save(buf,format="PNG")
  st.download_button("Скачать карту Grad-CAM",buf.getvalue(),file_name="gradcam.png",mime="image/png")
else: st.info("Загрузите изображение ЭКГ для демонстрации.")
st.divider(); st.caption("Показывайте независимые тестовые метрики отдельно. Не настраивайте пороги на test.")
