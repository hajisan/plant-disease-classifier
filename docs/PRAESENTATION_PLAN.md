# Præsentationsplan — Plant Disease Classifier
## ML Eksamen, EK 4. semester | 10 minutter

> **Format til designer:** Hver slide har kun overskrifter/bullets — ingen brødtekst på selve sliden.
> Speaker notes beskriver hvad der siges mundtligt.
> [SCREENSHOT: beskrivelse] markerer billeder/visuals der indsættes.

---

## Slide 1 — Titel + Disposition

**På sliden:**
- Plant Disease Classifier
- ResNet50 Transfer Learning til klassifikation af plantesygdomme

**Disposition (bullets):**
- Problemet
- Datasættet
- Arkitektur
- Udfordringer & løsninger
- Resultater
- Hvad ville vi gøre bedre

**Speaker notes:**
Jeg har bygget en model der kan klassificere plantesygdomme fra billeder. Den bruger transfer learning med ResNet50 og opnår 87.82% test accuracy på 35 klasser fordelt på 7 planter.

---

## Slide 2 — Problemet

**På sliden:**
- Plantesygdomme er svære at identificere visuelt
- Samme sygdom kan se ens ud på forskellige planter
- Tidlig detektion er afgørende for afgrødeudbytte

**[SCREENSHOT: To billeder side om side — Tomato_Early_blight og Potato_Early_blight]**

**Speaker notes:**
En landmand kan ikke altid skelne mellem sygdomme med det blotte øje. Tomato Early Blight og Potato Early Blight er et godt eksempel — de stammer fra samme plantefamilie (Solanaceae) og sygdommene manifesterer sig næsten identisk. Modellen ser kun pixels, ikke plantetype — det er en grundlæggende udfordring.

---

## Slide 3 — Datasættet

**På sliden:**
- 35 klasser — plante + sygdom kombinationer
- 7 planter: Cauliflower, Corn, EggPlant, Potato, Rice, Tomato, Wheat
- ~25.000 træningsbilleder
- Kritisk ubalance: 1:143 ratio

**[SCREENSHOT: class_weight_dict output — vis Rice ~23.5, Tomato_YLCV ~0.16]**

**Speaker notes:**
Datasættet er hentet fra Roboflow og har en kraftig ubalance. Den mindste klasse, Rice Brown Spot, har kun 26 billeder i træningssættet. Den største, Tomato Yellow Leaf Curl Virus, har 3.721. Det er en 1:143 ratio. Ubalancen afspejler virkeligheden — nogle sygdomme er sjældne og svære at dokumentere i felten. Løsningen var class weighting, som I kan se her: en fejl på Rice koster 23 gange mere i loss end en fejl på Tomato.

---

## Slide 4 — Arkitektur

**På sliden:**
- ResNet50 pretrænet på ImageNet — 1,2 millioner billeder
- Alle lag frosset — kun custom head trænes
- Custom head: Flatten → Dense(30, ReLU) → Dropout(0.2) → Dense(30, ReLU) → Dense(35, Softmax)
- Input: 100×100 px RGB

**[SCREENSHOT: model.summary() — fremhæv Trainable params: 985.085 (3.76 MB)]**

**[SCREENSHOT: custom head koden — de 6 linjer]**

**Speaker notes:**
Jeg bruger transfer learning med ResNet50 — en CNN pretrænet på 1,2 millioner billeder. Den har allerede lært at genkende kanter, teksturer og former. Jeg fryser alle ResNet-lagene og tilføjer kun min egen custom head ovenpå. Det betyder at jeg kun træner 985.000 parametre ud af 24 millioner — altså 4% af modellen. Resten er ImageNets eksisterende viden. Det er effektivt og undgår overfitting på et relativt lille datasæt.

---

## Slide 5 — Udfordringer & løsninger

**På sliden:**

| | Epochs | LR | Resultat |
|--|--|--|--|
| Kørsel 1 | 10 | 0.001 | Ustabil træning |
| Kørsel 2 | 20 | 0.0001 | Val 87% / Test 24.5% |
| Kørsel 3 | 20 | 0.0001 + rettet data | **87.82%** |

- Index-mismatch: Rice_Bacterial_leaf_blight manglede i test-split
- Class weighting løste ubalancen

**[SCREENSHOT: accuracy curve — val (orange) starter højere end train (blå), begge konvergerer mod 88%]**

**[SCREENSHOT: loss curve — train og val loss falder konsistent, val loss 1.70 → 0.38 over 20 epochs]**

**Speaker notes:**
Første kørsel var ustabil — learning rate på 0.001 kombineret med aggressive class weights fik optimizeren til at overshoot. Anden kørsel med lavere learning rate gav val accuracy på 87%, men test accuracy var kun 24.5%. Årsagen var et index-mismatch: klassen Rice Bacterial Leaf Blight fandtes slet ikke i test-splittet. Keras nummererer klasser alfabetisk, så alle efterfølgende klasser var forskudt med ét index — 17 ud af 35 klasser blev evalueret mod forkerte labels. Løsningen var at flytte 3 billeder fra valid til test. Tredje kørsel gav 87.82% test accuracy med stabil konvergens som I kan se på kurven.

---

## Slide 6 — Resultater

**På sliden:**
- Val accuracy: 87.85%
- Test accuracy: 87.82%
- Val loss: 1.70 → 0.38 (20 epochs)
- Train accuracy < Val accuracy — forventet pga. augmentering

**[SCREENSHOT: Confusion matrix]**

**Speaker notes:**
87.82% test accuracy på 35 ubalancerede klasser er et stærkt resultat. Confusion matrixen viser at diagonalen generelt er mørk — modellen klassificerer korrekt. Off-diagonal er næsten tom, men man kan se at Tomato og Potato Early/Late blight forveksles — det er biologisk forventeligt. Rice-klasserne har lyse diagonalfelter, hvilket afspejler de 26 træningsbilleder. At train accuracy er lavere end val accuracy skyldes augmentering — modellen ser forvrængede billeder under træning, men evalueres på uforvanskede billeder. Det er et godt tegn, ikke underfitting.

---

## Slide 7 — Demo

**På sliden:**
- Live demo — Gradio app

**[SCREENSHOT: Gradio app med et billede og prediction — alternativ til live demo]**

**Speaker notes:**
Her er appen i praksis. Man uploader et billede, og modellen returnerer de fem mest sandsynlige klasser med confidence scores. [Vis live eller beskriv screenshottets prediction og confidence.]

---

## Slide 8 — Hvad ville vi gøre bedre

**På sliden:**
- Større input: 224×224 px (ResNet's native størrelse)
- Fine-tuning: optø øverste ResNet-lag med lr ~0.00001
- Mere data til Rice-klasserne (26 billeder er for lidt)

**Speaker notes:**
Vi skalerede input til 100×100 for at spare beregningstid, men ResNet50 er designet til 224×224 — detaljer mistes ved nedskalering. Fine-tuning af de øverste ResNet-lag ville give mere domænespecifikke features. Og uanset class weighting er 26 billeder simpelthen for lidt til solid læring for Rice-klasserne.

---

## Screenshots der mangler

- [x] Tomato_Early_blight og Potato_Early_blight side om side (fra datasættet)
- [x] class_weight_dict output (fra notebook output)
- [x] model.summary() output
- [x] Custom head kode (6 linjer)
- [x] Training curve kørsel 3 — accuracy (val starter højere end train, augmentering)
- [x] Training curve kørsel 3 — loss (val loss 1.70 → 0.38, stabil konvergens)
- [x] Confusion matrix
- [x] Gradio app med prediction (Corn_Northern_Leaf_Blight, 97% confidence)
