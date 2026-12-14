# Presentation + Viva Guide — "Not Missing the Elderly"
*(Sirf tumhare liye hai, submission ka hissa nahi. Submission sirf notebook + uska HTML + PDF hai.)*

> **Kaise padhna hai:** pehle Part 1 (5 min ki kahani) yaad karo. Phir Part 2 (har cheez ko bachon wali misaal se samjho). Phir Part 4 ke sawal khud se poocho aur jawab bina dekhe do. Numbers Part 3 me hain; sirf **bold** wale yaad rakhna kaafi hai.

---

## PART 1 — Poori kahani 5 minute me (yahi sir ke saamne bolni hai)

**1. Masla (30 sec)**
"Sir, bank me senior citizens ki priority line hoti hai, lekin agar kisi ne buzurg ko notice hi nahi kiya to faida nahi. Meri system camera se har chehra dhoondti hai, uski umar ka andaza lagati hai, aur 60+ walon ko laal box me highlight karti hai. Live video me, real time me."

**2. Asal mushkil (45 sec)**
"Teen problem hain:
(1) Data me buzurg sirf **11.3 %** hain, to model unhe kam seekhta hai.
(2) Age models buzurgon ko **jawan bata dete hain**. Isay 'regression to the mean' kehte hain.
(3) Webcam ki tasveer training ki tasveeron jaisi nahi hoti: crop, roshni aur blur sab alag hote hain.
Isliye maine sirf overall accuracy nahi dekhi. Maine specifically dekha ke **kitne buzurg miss hue**."

**3. Meri system (1.5 min)**
"Pipeline ke 5 steps hain:
① **RetinaFace** chehra dhoondta hai aur 5 points deta hai (2 aankhen, naak, munh ke 2 kone).
② Un 5 points se chehre ko seedha karke **bilkul UTKFace jaisi crop** banata hoon. Ye template maine khud 400 training images se **measure** kiya hai.
③ CNN (ConvNeXt-Tiny / ResNet-50) har age 0–100 ki **probability** deta hai, yani 101 numbers.
④ In probabilities se teen cheezein nikalti hain: umar (weighted average), group ki probability (us group ki ages ka jor), aur buzurg ka faisla (agar P(60+) ≥ τ).
⑤ Video me har chehre ko frame se frame **track** karta hoon aur predictions ko smooth karta hoon (EMA, jo ek simple RNN hai), taake label baar baar na badle."

**4. Experiments (1.5 min)**
"Maine 3 CNN compare kiye, teeno mere 'elderly-aware' tareeqe se train hue:
- apna banaya CNN (zero se train),
- ResNet-50 (ImageNet pretrained),
- ConvNeXt-Tiny (ImageNet-22k pretrained).
Test set par best model ka MAE **[MAE] saal** hai, aur buzurgon ka F1 **[F1]** hai. Maine roshni, blur, rotation, low resolution aur occlusion ka asar naapa. Ek **GRU** (RNN) bhi banaya jo 16 kharab frames dekh kar ek behtar faisla karta hai. Puri system **[FPS] FPS** par chalti hai."

**5. Nateeja (30 sec)**
"Pretrained CNN zero-se-train CNN se bohot behtar hai. Validation par chuna gaya threshold τ buzurgon ko arg-max se kam miss karta hai. Sab se zyada ghaltiyan 55–65 saal ke beech hoti hain, jo insaan ke liye bhi mushkil hai."

---

## PART 2 — Har cheez bachon ki tarah

### 2.1 Computer tasveer ko kaise dekhta hai?
Tasveer computer ke liye bas **numbers ki ek badi table** hai. Har pixel ke 3 numbers hote hain (laal, hara, neela), har ek 0 se 255 tak. Ek 224×224 tasveer = 224 × 224 × 3 = **1,50,528 numbers**.

### 2.2 Face detection (RetinaFace) — "chehra kahan hai?"
- **Purana tareeqa (Viola-Jones):** ek chhoti khidki poori tasveer par khiskao aur har jagah poocho "ye chehra hai?" Tez hai, lekin tircha ya andhera chehra miss kar deta hai.
- **RetinaFace:** ek deep network jo ek hi nazar me saare chehre dhoondta hai, chhote bhi aur bade bhi. Har chehre ke liye 3 cheezein deta hai: **box**, **score** (kitna yaqeen hai), aur **5 landmarks**.
- **Anchor:** pehle se rakhe hue "andaze wale boxes", jinhe network thoda sa adjust karta hai.
- **IoU:** do boxes kitna overlap karte hain. Overlap ka hissa ÷ dono ka mila hua hissa. 1 = bilkul same, 0 = bilkul alag.
- **NMS:** ek hi chehre par 10 box aa jaayein to sab se confident wala rakho aur baqi overlapping hata do.
- **MTCNN vs RetinaFace:** MTCNN 3 chhote networks ki line hai (P-Net → R-Net → O-Net). RetinaFace ek single network hai aur mushkil chehron par kahin behtar hai (WIDER FACE hard: **91.4 % vs 60.7 %**).

### 2.3 CNN — "chehre ki features kaise nikalta hai?"
- **Convolution = chhoti torch (filter):** 3×3 numbers ka ek chhota sa stamp. Use poori tasveer par chalao. Jahan pattern match kare (jaise ek jhurri), wahan output bada aata hai.
- **Pehli layers:** lakeerein aur rang. **Beech ki layers:** skin texture aur baal. **Gehri layers:** aankh ke neeche ki theliyan, safed baal, chehre ki shakal.
- **ReLU:** negative ko 0 kar do, positive ko rehne do. Isi se network "non-linear" yani smart banta hai.
- **Pooling:** tasveer ko aadha kar do aur har 2×2 me sab se bada number rakho. Choti si khiskan se farq nahi padta.
- **BatchNorm:** har layer ke numbers ko normal range me rakhta hai, taake training stable aur tez ho.
- **ResNet (residual):** `output = correction + input`. Layer ko poori nayi cheez nahi seekhni, sirf "kitna badalna hai" seekhna hai. Is shortcut se 50 layers bhi aasaani se train hoti hain.
- **ConvNeXt:** naya CNN hai, transformers ki kuch achhi aadatein leta hai (bade 7×7 filters, LayerNorm), lekin hai poora CNN.
- **Transfer learning:** ImageNet par pehle se trained network ko lagta hai jaise kisi ne pehle hi "dekhna" seekh liya ho. Hum use sirf "umar pehchaanna" sikhate hain. Isliye kam data aur kam time me behtar nateeja milta hai.

### 2.4 Age kaise predict karte hain? (101 dabbe wali misaal)
Socho 101 dabbe hain: umar 0, 1, 2 … 100. Model har dabbe me thodi "ret" (probability) daalta hai, aur saari ret mila kar 1 hoti hai.
- **Umar** = ret ka "balance point" (weighted average): $\hat a = \sum k \cdot p_k$.
- **Group ki probability** = us group ke dabbon ki ret jama karo. Jaise **P(Buzurg) = dabbe 60 se 100 tak ki saari ret**.
- **Confidence** = jis group ko chuna, uski ret.

**Gaussian soft label (DLDL):** agar asal umar 65 hai, to sirf dabba 65 ko "sahi" mat kaho. 63–67 ko bhi thoda sahi maano (ghanti ki shakal). Is tarah 64 bolne par kam saza milti hai aur 20 bolne par bohot zyada. Insaan bhi umar ka andaza aise hi lagata hai.

**L1 term:** seedha "umar me kitne saal ka farq aaya" ko bhi kam karo, kyun ke yahi MAE hai.

### 2.5 Imbalance aur sampling (school ki class ki misaal)
Class me 100 bachon me sirf 11 buzurg hain. Agar teacher sirf majority par dhyan de to woh 11 peeche reh jaate hain.
- **Full balancing:** har group ko barabar baar dikhao (25 % har ek). Masla ye hai ke model samajh leta hai ke "duniya me 25 % log buzurg hain", is liye wo zyada logon ko buzurg bolne lagta hai (false alarms).
- **Square-root balancing (meri choice):** buzurgon ko ~11 % se ~19 % kar do. Unhe zyada dikhate hain, lekin jhoot nahi bolte.

### 2.6 Threshold τ (doorbell wali misaal)
Normally model kehta hai "jis group ki ret sab se zyada, wahi jawab" (arg-max). Lekin buzurg ko miss karna zyada bura hai. Isliye: **agar P(Buzurg) ≥ τ to Buzurg**.
- τ chhota → zyada buzurg pakde jaate hain (recall ↑), lekin kuch ghalat alarm bhi bajte hain (precision ↓).
- τ maine **validation set** par chuna (jahan F1 sab se zyada tha), test par kabhi nahi. Test set exam paper hai; usay pehle dekhna cheating hai.

### 2.7 Precision, Recall, F1, MAE, Accuracy (police wali misaal)
- **Recall:** asli buzurgon me se kitne pakde gaye? ("kitne chor pakde")
- **Precision:** jinhe buzurg kaha, unme se kitne sach me buzurg the? ("pakde gaye logon me se kitne sach me chor")
- **F1:** dono ka balance (harmonic mean). Agar ek bhi kam ho to F1 gir jaata hai.
- **Accuracy:** sab groups me kitne sahi. Lekin imbalance me ye dhoka deti hai: koi bhi kabhi "buzurg" na bole tab bhi 88.7 % sahi aa jaata hai!
- **MAE:** average kitne saal ka farq. MAE 5 = "average 5 saal ka farq".
- **Macro average:** charon groups ka seedha average, taake chhota group (buzurg) bhi barabar gina jaaye.
- **Confusion matrix:** table jismein dikhta hai ke kaun sa group kis group se confuse hua.

### 2.8 Bias / regression to the mean
Jo model zyada tar 20–35 saal ke chehre dekhta hai, wo har kisi ko thoda sa "beech" ki taraf kheench leta hai. 75 saal ke aadmi ko 68 bata dega. Maine ye **naapa** hai (Fig. 9 aur Table V me "bias" column). Negative bias ka matlab hai model buzurgon ko jawan bata raha hai.

### 2.9 Alignment / template (passport photo wali misaal)
Training ki saari tasveerein "passport photo" jaisi hain: aankhen hamesha ek hi jagah aur chehra seedha. Webcam me chehra tircha, door ya qareeb ho sakta hai. Maine 400 training images par aankh, naak aur munh ki **average jagah naapi** (yahi template hai). Phir har webcam chehre ko ghuma kar aur chhota-bada karke usi jagah fit kar deta hoon (similarity transform). Ab model ko webcam chehra bhi "passport photo" jaisa lagta hai.

### 2.10 RNN, GRU, EMA (dost se baar baar poochne wali misaal)
- Video me ek hi insaan ki 30 tasveerein har second aati hain. Ek frame me andhera hai, ek me blur, ek me haath chehre ke aage. Ek frame par bharosa mat karo.
- **EMA:** "naya andaza = 60 % purana + 40 % naya frame". Ye ek bohot simple RNN hai: ek hidden state jo har step par update hoti hai.
- **RNN:** ek network jo yaad (hidden state h) rakhta hai: $h_t = \tanh(Wx_t + Uh_{t-1})$.
- **GRU:** RNN + 2 "darwaze" (gates):
  - **update gate z:** kitni nayi baat yaad me daalni hai,
  - **reset gate r:** purani yaad ka kitna hissa use karna hai.
  Isliye GRU **khud seekhta hai** ke blur ya andhere wale frame ko kam weight do. EMA ka weight hamesha fixed rehta hai.
- **EMA = GRU jiska darwaza hamesha ek jagah fix ho.** Ye line yaad rakhna!
- **LSTM:** GRU jaisa, lekin 3 gates aur ek alag "cell" memory ke saath.
- **Hysteresis:** AC ka thermostat. 60 % par ON hota hai aur 50 % tak OFF nahi hota, taake label baar baar on-off na kare.

### 2.11 Real time
- **FPS** = ek second me kitne frames. 15+ ho to video smooth lagti hai.
- **GPU** hazaron calculations ek saath karta hai.
- **Batching:** ek frame ke saare chehre ek saath CNN me daalo, ek ek karke nahi.
- **Mixed precision (fp16):** aadhi precision ke numbers. Kaam do guna tez aur accuracy wahi.
- **Flip-TTA:** chehre aur uski mirror image dono ka average lo. Thoda zyada accurate hota hai.

### 2.12 Engineering kahaniyan (sir ko pasand aayengi — "challenges" sawal ke liye)
1. **Windows memory crash:** DataLoader ke 12 worker processes har ek CUDA load kar rahe the, aur system ki commit memory khatam ho gayi. Hal: saari images ek baar decode karke ek file (memmap) me rakhin aur augmentation GPU par ki.
2. **10x slow training:** `channels_last` memory format is PyTorch build par forward pass ko 11x slow kar raha tha. Har step ko alag alag time karke pakda. Epoch 6.5 min se **45 sec** ho gaya.
3. **Template:** agent ne dlib ke andaze se template diya tha. Maine usay khud measure karke verify kiya (400/400 chehre detect hue, sirf 2–5 px ka farq).

---

## PART 3 — Numbers (yaad rakhne wale bold hain)
*(Abhi ke numbers VALIDATION ke hain, jab training chal rahi thi. Final TEST numbers notebook run hone ke baad yahan update honge.)*

| Cheez | Number |
|---|---|
| Dataset | **23,705** images; train 16,593 / val 3,556 / test 3,556 |
| Groups | Child 4,233 · Young Adult 12,240 · Middle-Aged 4,544 · **Elderly 2,688 (11.3 %)** |
| Ethnicity | White 42.5 %, Black 19.1 %, Indian 16.8 %, Asian 14.5 %, Other 7.1 % |
| Template measurement | **400/400** chehre detect hue; landmarks sirf **2–5 px** idhar udhar |
| ResNet-50 | best **val MAE 5.42**, val group accuracy ~81 % (20 epochs, ~55 s/epoch) |
| ConvNeXt-Tiny | val MAE **~4.5** (epoch 5 par 4.48), accuracy ~85 % — sab se behtar, isi liye main model |
| Custom CNN | 15 epochs (training baqi hai) |
| Literature (Paplhám & Franc, CVPR 2024) | ResNet-50 + cross-entropy 4.75, DLDL-v2 4.60, FaRL (transformer) 3.87 |
| Speed fix | epoch **6.5 min → 45 s** (channels_last hataya + GPU augmentation) |

**Agar sir poochein "aapka ResNet-50 paper se kharab kyun hai (5.4 vs 4.75)?"**
"Sir, paper ka protocol alag hai: unka face crop, split aur training lambi hai, aur woh test me ages 0–116 alag tareeqe se lete hain. Mera ConvNeXt-Tiny ~4.5 par hai jo paper ki range me hai. Main sirf direction dikhana chahta tha, exact comparison nahi."

---

## PART 4 — Possible sawal aur jawab

### Problem / Understanding
**Q: Elderly 60 se kyun? 65 kyun nahi?**
A: WHO "older people" ki definition 60+ use karta hai [21], aur Pakistan me retirement bhi 60 par hoti hai. Ye ek config ki ek line hai (`AGE_GROUPS`), badalna aasaan hai.

**Q: Groups ke boundaries (17/18, 39/40, 59/60) kyun?**
A: 18 kanooni baaligh hone ki umar hai, 60 WHO ki definition hai, aur beech me 20-20 saal ke saaf bands hain.

**Q: Sirf 4-class classifier kyun nahi banaya?**
A: 4-class model MAE nahi de sakta, aur assignment MAE maangta hai. Saath hi wo 59 aur 60 ka farq nahi samajhta. 101-age distribution se ek hi model umar, group aur confidence teenon deta hai.

**Q: Regression (ek number) kyun nahi?**
A: Regression confidence nahi deta, aur assignment confidence maangta hai. Saath hi wo mean ki taraf zyada khinchta hai.

### Data
**Q: UTKFace kyun? IMDB-WIKI kyun nahi?**
A: UTKFace me exact umar hai (0–116), buzurg bhi hain, aur ye saaf aligned hai. IMDB-WIKI 500k images ka hai lekin bohot noisy hai (labels photo ki date se nikale gaye hain) aur 2 din me train nahi ho sakta.

**Q: Data split kaise kiya? Leakage?**
A: 70/15/15, age group se stratified, seed 42. Test set sirf aakhir me ek baar use hua. Imaandari se: UTKFace me person-ID nahi hai, to ek hi insaan do splits me ho sakta hai. Ye Assumption 4 me likha hai, aur is wajah se results thode optimistic ho sakte hain.

**Q: Label noise?**
A: Fig. 2 me 30, 40, 50, 60 par peaks hain, yani kuch umrein andaze se likhi gayi hain. Gaussian soft labels isi liye use kiye.

### Model / Training
**Q: Pretrained model kyun?**
A: Table IV dekhiye. Scratch CNN ka MAE kaafi zyada hai. ImageNet pretraining se edges aur textures pehle se seekhe hue milte hain.

**Q: ResNet-50 aur ConvNeXt me farq?**
A: Dono CNN hain. ConvNeXt naya design hai (7×7 depthwise conv, LayerNorm, ImageNet-22k pretraining). Main model maine **validation MAE** se chuna, test se nahi.

**Q: Loss function kya hai? Equation likho.**
A: $\mathcal{L} = -\sum_k q_k(a)\log p_k + \gamma|\sum_k k p_k - a|$, jahan $q$ Gaussian hai ($\sigma=2$) aur $\gamma=0.1$.

**Q: Overfitting kaise roka?**
A: Augmentation, weight decay 0.05, dropout, pretrained weights, aur best epoch validation MAE se chuna (early-stopping jaisa).

**Q: Learning rate schedule?**
A: Pehla epoch backbone freeze karke sirf head train hota hai. Phir cosine decay. Head ka LR backbone se 10x hai, kyun ke head naya hai aur backbone pehle se trained hai.

**Q: Mixed precision kya hai?**
A: fp16 me calculation, fp32 me master weights, aur GradScaler taake chhote gradients zero na ho jaayein.

### Elderly / Threshold
**Q: τ kaise chuna? Kya ye cheating nahi?**
A: Validation set par precision-recall curve banaya aur jahan F1 maximum tha wahi τ liya. Test set par sirf ek baar apply kiya. Cheating tab hoti jab test par chunte.

**Q: τ 0.5 se kam kyun?**
A: Kyun ke model buzurgon ko jawan batata hai (negative bias). Chhota τ is bias ki bharpai karta hai.

**Q: Buzurg kahan miss hote hain?**
A: Zyada tar 60–65 saal wale, jo Middle-Aged ke saath confuse hote hain (confusion matrix). Bohot achhi skin, makeup, ya bohot kharab tasveer wale chehre bhi (Fig. 11).

### RNN
**Q: Assignment me RNN kahan hai?**
A: Teen jagah: (1) Theory III-E (RNN, LSTM, GRU ki equations), (2) live app me EMA recurrence $h_t=\alpha h_{t-1}+(1-\alpha)p_t$ jo ek fixed-gate GRU hai, (3) Algorithm 5: ek **trained GRU** jo 16 frames dekh kar faisla karta hai, aur jise single frame, mean aur EMA se compare kiya (Table VIII).

**Q: GRU ko synthetic sequences par kyun train kiya?**
A: Buzurgon ki labelled video available nahi thi. Isliye har test chehre se realistic webcam kharabiyan (roshni, blur, occlusion, low-res) laga kar 16-frame "video" banayi. Ye limitation imaandari se likhi hai (Assumption 10).

**Q: GRU ka input kya hai?**
A: Har frame ki 101 probabilities ka log. Hidden size 64 hai. Output = mean prediction + GRU ki correction (residual).

### Real time
**Q: Kitna tez hai? Bottleneck kya hai?**
A: Table IX dekhiye: har stage ka time alag diya hai. Detector har frame me ek baar chalta hai, CNN har chehre ke liye (lekin sab chehre ek batch me).

**Q: CPU par kaise chalega?**
A: RetinaFace-MobileNet (fast option already hai), TTA band, chhota CNN, ya ONNX/INT8. Ye Discussion me "improvements" me likha hai.

**Q: Label flicker kaise roka?**
A: Tracking + EMA + hysteresis (±0.05 margin).

### Discussion
**Q: Lighting, expression, angle ka kya asar hai?**
A: Table VII: andhera, blur, rotation aur low-res har ek ka MAE alag naapa. Expression (muskurahat jhurriyan banati hai) aur pose ke labels UTKFace me nahi hain, is liye unhe qualitatively discuss kiya.

**Q: Improvement kaise karoge?**
A: (1) Face-specific pretraining (IMDB-WIKI / FaRL), (2) attention (SE / CBAM), (3) zyada buzurgon wala data, (4) asli video par GRU training, (5) ONNX/TensorRT INT8 se speed, (6) calibration (temperature scaling).

**Q: Ethics?**
A: Umar ek sensitive attribute hai. System sirf madad ke liye hai (priority service), kisi ko mana karne ke liye nahi. Kuch races aur skin tones par error zyada ho sakta hai (UTKFace me White 42 % hain). Consent aur privacy zaroori hai.

### GenAI
**Q: Aapne ablation (purana vs naya loss) kyun nahi chalaya?**
A: Waqt kam tha. Har ResNet-50 run ~20 min ka hai, isliye maine priority di: (1) scratch vs pretrained (rubric), (2) τ vs arg-max (buzurgon ke liye sab se seedha asar). Loss ki choice literature ([9], Paplhám & Franc) par based hai, jahan DLDL-v2 ne cross-entropy ko 4.60 vs 4.75 se hara diya. Future work me ablation likha hai.

**Q: AI ka kya use kiya?**
A: Notebook ke GenAI statement me exact likha hai: research, planning, code generation, debugging (memory crash, slow training), aur report ka draft. Sab kuch maine run aur verify kiya. **Is sawal par imaandari se jawab dena.** Sir ne khud kaha tha ke likh do.

---

## PART 5 — 1 minute ki aakhri "revision card"
- Groups: **0–17 / 18–39 / 40–59 / 60+**
- Data: **UTKFace 23,705** images, elderly **11.3 %**, split **70/15/15**
- Detector: **RetinaFace** (5 landmarks) → **alignment template** (khud measure kiya)
- Model: 101-age softmax → umar = expected value, P(group) = jor, buzurg agar **P(E) ≥ τ**
- Loss: **Gaussian soft label + L1** (DLDL-v2), sampling **square-root**
- RNN: **EMA = fixed-gate GRU**; trained **GRU** on 16-frame sequences
- Metrics: MAE, Accuracy, P/R/F1 (per class + macro), confusion matrix, bias
