# Presentation + Viva Guide — "Not Missing the Elderly"
*(Sirf tumhare liye hai, submission ka hissa nahi. Submission sirf notebook + uska HTML + PDF hai.)*

> **Waqt kam hai? Sirf PART 0 padho (2 min).** Baqi sab tafseel hai, zaroorat ho to dekhna.

---

## PART 0 — Sirf ye padh lo (2 minute)

**System ek line me:** camera → chehra dhoondo → seedha karo → CNN umar batata hai → 60+ ho to laal box.

**Flow (5 steps):**
1. **RetinaFace** chehra + 5 points (aankhen, naak, munh) dhoondta hai.
2. 5 points se chehra **seedha** karte hain, bilkul training photos jaisa.
3. **CNN** har umar 0–100 ki probability deta hai (101 numbers).
4. **Umar** = in ka average. **P(Buzurg)** = 60–100 wali probabilities ka jor. Agar P(Buzurg) ≥ **τ** → buzurg.
5. Video me har chehra **track** hota hai aur prediction **smooth** hoti hai (EMA = simple RNN). Label flicker nahi karta.

**3 models:** apna CNN (zero se) · ResNet-50 (pretrained) · ConvNeXt-Tiny (pretrained, sab se achha: MAE 4.36, buzurg recall 86 %).

**Sab se important finding:** model buzurgon ko **jawan** batata hai (70+ ko ~7 saal kam). Hal: τ ko 0.5 se neeche rakha (validation par chuna) → zyada buzurg pakde gaye.

**RNN kahan hai?** (1) theory, (2) EMA live app me, (3) trained **GRU** jo 16 kharab frames dekh kar faisla karta hai.

### Har metric ka aasaan matlab (sir poochein "is ka matlab kya hai?")
| Metric | Aasaan matlab | Sir ko ek line |
|---|---|---|
| **MAE** | Average kitne saal ka farq. MAE 4.5 = "aam taur par 4–5 saal upar ya neeche" | "Predicted aur asal umar ka average absolute farq, saalon me." |
| **MAE 60+** | Sirf buzurgon ka MAE | "Buzurgon par model kitna sahi hai, alag se." |
| **Bias** | Farq ka *nishaan* bhi dekho. Minus = model jawan bata raha hai | "Mean signed error; negative ka matlab under-estimation." |
| **Accuracy** | 100 chehron me se kitno ka group sahi | "Correct groups ÷ total. Imbalance me dhoka deti hai." |
| **Precision** (Elderly) | Jinhe "buzurg" kaha, unme se kitne sach me buzurg the | "TP ÷ (TP + FP): galat alarm kitne kam hain." |
| **Recall** (Elderly) | Asli buzurgon me se kitne pakde gaye | "TP ÷ (TP + FN): kitne buzurg miss nahi hue." **Hamare liye sab se important.** |
| **F1** | Precision aur Recall ka balance; dono me se ek bhi gira to F1 gira | "Harmonic mean of P and R." |
| **Macro F1** | Charon groups ka F1 nikal kar seedha average | "Har group barabar gina jaata hai, chhota group bhi." |
| **Confusion matrix** | Table: asli group (row) vs predicted group (column) | "Kaun kis se confuse hota hai: Middle-Aged ↔ Elderly sab se zyada." |
| **Confidence** | Chune gaye group ki probability (jaise "Young Adult 85 %") | "Softmax probability ka jor us group ki ages par." |
| **τ (threshold)** | P(Buzurg) kitni ho to "buzurg" kahein. Chhota τ = zyada buzurg pakde, zyada galat alarm | "Validation par F1 maximize karke chuna, test par nahi." |
| **FPS** | Ek second me kitni frames process hoti hain. 15+ = smooth video | "Frames per second; real-time ka paimana." |
| **Validation vs Test** | Validation = practice paper (settings chunne ke liye). Test = final exam (sirf ek baar) | "Test set kabhi tuning me use nahi hua." |

TP = sahi pakda (buzurg ko buzurg kaha) · FP = galat alarm (jawan ko buzurg kaha) · FN = miss (buzurg ko jawan kaha).

### Demo video (repo me `outputs/webcam_demo.webm`)
- **Kya hai:** apni phone video (4 dost, 10.5 sec), 720p, final model laga hua.
- **Kya dikhta hai:** charon ke chehre detect hote hain, sab "Young Adult" (umar ~23–37), aur **koi galat ELDERLY alarm nahi**.
- **Kamzori:** door wala white-shirt banda chhoti face ki wajah se kabhi kabhi "Middle-Aged" dikhta hai. Ye wahi baat hai jo robustness table me hai: chhota chehra = zyada error.
- **Agar sir poochein "buzurg to video me hai hi nahi?"** "Sir, buzurg wala hissa notebook ke group photo aur synthetic video demo me hai (laal boxes). Ye video dikhati hai ke real camera par multi-face aur false alarm ke baghair kaam karta hai."

### Custom CNN — "kaise banaya?" (sir zaroor poochenge)
**Idea:** 5 dabbe (blocks) ek ke baad ek. Har dabba tasveer ko **aadha chhota** karta hai aur **channels double** karta hai.

**Ek block** = `Conv 3×3 → BatchNorm → ReLU → Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2`

| Block | Channels | Tasveer ka size |
|---|---|---|
| input | 3 (RGB) | 224 × 224 |
| 1 | 32 | 112 × 112 |
| 2 | 64 | 56 × 56 |
| 3 | 128 | 28 × 28 |
| 4 | 256 | 14 × 14 |
| 5 | 512 | 7 × 7 |

Phir: **Global Average Pooling** (har channel ka average → 512 numbers) → **Dropout 0.3** → **Linear 512 → 101** (har umar ka score) → softmax.
**Total parameters: 4.8 million** (ResNet-50 me 23.7 M hain).

**Har cheez kyun?** (agar sir poochein)
- **3×3 conv do baar:** do 3×3 mil kar 5×5 jitna area dekhte hain, lekin kam parameters aur ek extra ReLU ke saath (VGG wala idea).
- **BatchNorm:** training stable aur tez.
- **ReLU:** non-linearity; is ke baghair poora network ek seedhi line ban jaata.
- **MaxPool:** size aadha, choti khiskan se farq nahi; aage wali layers bada area dekhti hain.
- **Channels double:** size kam hota hai to zyada features rakhne ki jagah milti hai (pehle lakeerein, aakhir me jhurriyan/safed baal).
- **Global Average Pooling:** Flatten ki jagah, taake parameters kam hon aur overfitting kam ho.
- **Dropout 0.3:** training me 30 % neurons random band, taake model ratta na lagaye.
- **101 outputs:** har umar 0–100 ka ek, taake umar (MAE) aur group (confidence) dono nikal sakein.
- **Training:** zero se (random weights), LR 10⁻³, 15 epochs, wahi loss (Gaussian soft labels + L1).

**Ek line:** "Sir, ye VGG-style chhota CNN hai: 5 conv blocks, har block me size aadha aur channels double, phir global average pooling aur 101-way output. Isse dikhaya ke pretrained network kitna behtar hai."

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

## PART 3 — FINAL numbers (TEST set) — bold wale yaad karo

| Model | MAE (saal) | MAE 60+ | Accuracy | Elderly Recall | Elderly F1 |
|---|---|---|---|---|---|
| Custom CNN (zero se, 4.8 M params) | 6.05 | 9.24 | 80.1 % | 75.4 % | 0.738 |
| ResNet-50 (pretrained) | 5.20 | 8.19 | 81.2 % | 77.7 % | 0.746 |
| **ConvNeXt-Tiny (MAIN)** | **4.36** | **6.61** | **84.3 %** | **86.4 %** | **0.779** |

**τ ka asar (main model):** arg-max (normal) → τ = **0.25**: Elderly recall **75.9 % → 86.4 %**, precision 79.1 % → 70.9 %, F1 0.775 → 0.779.
Matlab: 403 test buzurgon me se sirf **55 miss**; qeemat = thode zyada galat alarm (143 / 3153).

| Cheez | Number |
|---|---|
| Bias (buzurgon ko jawan batana) | 60–69: **−3.3** · 70–79: **−4.9** · 80+: **−5.0** saal |
| Confusion | 12 % buzurg → "Middle-Aged"; 20 % Middle-Aged → "Elderly"; bachche → buzurg sirf 0.2 % |
| Galtiyan kahan | 82 % miss buzurg 60–65 ke hain; 83 % galat alarm 50–59 ke hain (boundary par) |
| Calibration | bias −4.1 → −3.7 (thoda sa). Asli hal **τ** hai, calibration nahi |
| Robustness | roshni: max +0.2 saal · 24-px chehra: MAE **7.37** (sab se bada masla) · neeche ka chehra dhaka: +1.4 |
| Temporal (16 kharab frames) | single **6.02** → mean 5.65 → EMA 5.76 → **GRU 5.01** |
| Speed (RTX 3060) | **24 FPS** (1 chehra), **22 FPS** (6 chehre); MobileNet detector 26 / 24 |
| Real phone video | 4 log, 315 frames, **koi galat ELDERLY alarm nahi** |
| Dataset | **23,705** images; Elderly **2,688 (11.3 %)**; split 70/15/15 |
| Literature (Paplhám & Franc, CVPR 2024) | 3.87–4.78 → hamara **4.36 range ke andar** |
| Speed fix | epoch **6.5 min → 45 s** |

**Agar sir poochein "custom CNN itna bura kyun nahi?"** "Sir, Gaussian soft labels, sqrt sampling aur GPU augmentation ne scratch model ko bhi achha banaya, lekin pretrained ConvNeXt phir bhi 1.7 saal behtar hai."
**Agar sir poochein "ResNet-50 paper se kharab kyun (5.20 vs 4.75)?"** "Sir, paper ka crop, split aur training lamba hai. Mera main model ConvNeXt 4.36 par hai, jo paper ki range me hai."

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
