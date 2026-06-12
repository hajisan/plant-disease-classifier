# Blok 2 — Projekt-specifikt (Q&A)

> Kronologisk Q&A for hvert emne. Afsluttende konklusion opsummerer dine korrekte antagelser.

---

## Emner

1. CNN vs DNN
2. Transfer learning og ResNet50
3. De tre træningskørsler
4. Index-mismatch
5. Class weighting
6. Confusion matrix
7. sparse_categorical_crossentropy
8. Augmentering og train_accuracy

---

## 1. CNN vs DNN

**Spørgsmål:** Hvad er forskellen på en CNN og en DNN — og hvorfor bruger vi en CNN til billeder?

**Svar:** Er det ikke de forskellige machine learning modeller? Som er alt efter use casen?

**Opfølgning:** Hvad tilføjer en CNN som en DNN ikke har?

**Svar:** En CNN kan finde mønstre i billeder ved at bruge noget der hedder conv-lag og max pooling. Conv-laget scanner billedet med et filter og finder mønstre som kanter, farveovergange og teksturer.

**Konklusion:**
En DNN forbinder alle inputs direkte til alle neuroner — ved billeder: 30.000 inputs (100×100×3) forbundet til hvert neuron med unikke vægte. Det er tungt og mister spatial information.

En CNN tilføjer to nye lag-typer:
- **Conv-lag**: Et filter (typisk 3×3) glider over billedet med de *samme* 9 vægte for alle positioner (weight sharing). Resultatet er en feature map der viser *hvor* i billedet mønstret findes. Tidlige lag finder kanter og farver, sene lag finder komplekse mønstre.
- **Max pooling**: Reducerer feature mappets størrelse ved at beholde det højeste signal i hvert område. Ingen lærbare parametre.

**Feature map:** Et nyt "billede" der viser hvor filteret fandt sit mønster. Høj værdi = mønster fundet her. Et conv-lag har mange filtre (32, 64, 128...) → én feature map per filter → en stak feature maps som input til næste lag.

---

## 2. Transfer learning og ResNet50

**Spørgsmål:** Hvad er transfer learning og hvorfor bruger vi det?

**Svar:** ResNet50 er en pretrænet CNN model der allerede kan genkende visuelle features. Jeg bruger den fordi hvis jeg skulle lave min egen CNN model fra bunden ville det tage meget lang tid at træne.

**Spørgsmål:** Hvad betyder at fryse lagene og tilføje custom head?

**Svar:** ResNet er færdigtrænet på 1,2 millioner billeder fra ImageNet. Vi fryser lagene under backpropagation fordi vi ikke har nok data til at opdatere ResNets 25 millioner vægte — og der er ingen grund til det, fordi de allerede er justeret. I min custom head sker backpropagation fordi det kun er nogle få tusinde vægte.

**Konklusion:**
Transfer learning = genbruge viden (vægte) fra ét domæne (ImageNet) til et andet (plantesygdomme).

**Koden linje for linje:**
```python
resNet = ResNet50(input_shape=IMAGE_SIZE + [3], weights='imagenet', include_top=False)
```
- `[100, 100, 3]` — 100×100 pixels, RGB
- `weights='imagenet'` — loader prætrænede vægte
- `include_top=False` — fjerner ResNet's originale klassifikationshoved (1000 klasser)

```python
for layer in resNet.layers:
    layer.trainable = False
```
Fryser alle 23,5M ResNet-parametre — backpropagation springer dem over.

```python
layers = Flatten()(resNet.output)
```
Ruller ResNet's 3D feature map volumen ud til én 1D vektor. Broen mellem CNN og DNN.

```python
layers = Dense(30, activation='relu')(layers)
```
Første skjulte lag — 30 neuroner, ReLU. Domæne-specifik læring begynder.

```python
layers = Dropout(0.2)(layers)
```
Slukker 20% af neuroner tilfældigt per batch under træning. Forhindrer overfitting.

```python
layers = Dense(30, activation='relu')(layers)
```
Andet skjulte lag — endnu et abstraktionsniveau.

```python
layers = Dense(len(folders), activation='softmax')(layers)
```
Output-lag — `len(folders)` tælles automatisk til 35. Softmax → sandsynligheder der summer til 1.

```python
model = Model(inputs=resNet.input, outputs=layers)
```
Syr ResNet + custom head sammen til ét model-objekt.

**model.summary() viser:**
```
Total params:        24.572.797  (93.74 MB)
Trainable params:       985.085   (3.76 MB)
Non-trainable params: 23.587.712  (89.98 MB)
```
Vi trænede **4% af modellens parametre** og opnåede 87,82% test accuracy. Det er transfer learnings styrke i praksis.

**Ville flere lag i custom head give højere accuracy?**
Ikke nødvendigvis. De reelle flaskehalse er:
1. Input 100×100 i stedet for ResNet's native 224×224 — detaljer mistes ved nedskalering
2. Fine-tuning: optø de øverste ResNet-lag med meget lav lr (~0.00001)
3. Mere data til Rice-klasserne (26 billeder er for lidt uanset arkitektur)

Flere lag risikerer overfitting med kun 25.000 billeder.

---

## 3. De tre træningskørsler

**Første kørsel: 10 epochs, lr=0.001**
- Train accuracy *faldt* over tid — unormalt
- Val accuracy hoppede fra epoch til epoch — ingen konvergens
- Val loss faldt stadig ved epoch 10 — modellen var ikke færdig med at lære
- **Årsag:** For høj learning rate kombineret med aggressive class weights. Rice-klasser fik vægt ~50× — loss multipliceres med 50 → gradient bliver ~50× større → vægtopdatering = `0.001 × 50 × normal` = for stort skridt → optimizeren overshoter

**Anden kørsel: 20 epochs, lr=0.0001**
- Learning rate sænket 10× for at dæmpe de aggressive gradient-opdateringer
- 20 epochs gav modellen tid til at konvergere
- Val accuracy: 87% — men test accuracy: 24,5%
- **Årsag:** Index-mismatch — `Rice_Bacterial_leaf_blight` manglede i test-splittet

**Tredje kørsel: 20 epochs, lr=0.0001, rettet datasæt**
- `Rice_Bacterial_leaf_blight` tilføjet til test → alle tre splits har nu 35 klasser
- Test accuracy: **87,82%** — næsten identisk med val accuracy
- Val loss faldt konsistent fra 1.70 → 0.38 — ingen overfitting

**Din formulering:**
> Class weights gjorde gradienterne aggressive for de små klasser. Med lr=0.001 blev vægtopdateringerne for store — optimizeren overshoter og træningen blev ustabil. Ved at sænke lr til 0.0001 fik vi stadig de store gradient-opdateringer for Rice-klasserne, men i en størrelse modellen kunne lære stabilt fra.

---

## 4. Index-mismatch

**To separate problemer — vigtig distinktion:**

**Problem 1: Kritisk ubalance (class imbalance)**
- Rice_Brown_spot: 26 billeder i train
- Tomato_Yellow_Leaf_Curl_Virus: 3.721 billeder i train
- 1:143 ratio — modellen ser Rice-billeder ekstremt sjældent per epoch
- Løsning: **class weighting** via `compute_class_weight`

**Problem 2: Index-mismatch**
- `Rice_Bacterial_leaf_blight` fandtes slet ikke i test-splittet — klassen manglede fuldstændigt
- Keras nummererer klasser **alfabetisk**. Når én klasse mangler i test, forskydes alle efterfølgende klasser med 1 index
- Fra klasse 18 og frem evaluerede modellen mod forkerte labels — 17 ud af 35 klasser systematisk misalignede
- Derfor: test accuracy 24,5% mens val accuracy var 87% — modellen var god, men blev målt forkert
- Løsning: 3 billeder flyttet fra `valid/Rice_Bacterial_leaf_blight` til `test/Rice_Bacterial_leaf_blight` → alle tre splits har nu 35 klasser med alignede indices

---

## 5. Class weighting

**Hvad gør class weighting under backpropagation?**

Uden class weighting: modellen ser Tomato_YLCV ~143× oftere end Rice_Brown_spot per epoch. En fejl på Tomato koster det samme som en fejl på Rice. Modellen lærer at prioritere store klasser — det giver højest samlet accuracy med mindst indsats.

Med class weighting: loss for hver observation multipliceres med klassens vægt inden backpropagation. En fejl på Rice koster ~143× mere → gradienten er større → vægtopdateringen er større → modellen kan ikke tillade sig at ignorere Rice.

**Fra class_weight_dict outputtet:**
```
Index 29 (Tomato_Yellow_Leaf_Curl_Virus): vægt 0.164   ← billigst at fejle
Index 19 (Rice-klasse, ~26 billeder):     vægt 23.5    ← dyreste at fejle
```
`23.5 / 0.164 ≈ 143` — præcis 1:143 ratio afspejlet direkte i vægtene.

**`compute_class_weight('balanced')`** beregner automatisk vægtene fra klassernes frekvens i datasættet — jo sjældnere klasse, jo højere vægt. Bruges via `class_weight=class_weight_dict` i `model.fit`.

---

## 6. Confusion matrix

**Hvad viser den:**
- Rækker = den *rigtige* klasse (sandt label)
- Kolonner = hvad modellen *forudsagde*
- **Diagonal** = korrekte forudsigelser → vil gerne have den **mørk**
- **Off-diagonal** = forvekslinger → vil gerne have dem **lyse/tomme**

**Hvad din confusion matrix viser:**

Off-diagonal er generelt næsten tom — imponerende for 35 klasser. De forvekslinger der *er* kan forklares fagligt:
- **Tomato/Potato Early + Late blight** — samme Solanaceae-familie, samme sygdom på to planter, modellen ser kun pixels ikke plantetype
- **Tomato Septoria Leaf Spot vs Tomato Bacterial Spot** — begge manifesterer sig som små pletter på tomatblade, samme pixelmønster

Diagonalen:
- **Tomato-klasser**: meget mørk — mange billeder, modellen kender dem godt
- **Rice-klasser**: meget lys — få billeder, selv med class weighting er 26 for lidt
- **Eggplant og Cauliflower**: også lysere end gennemsnittet — bekræftes af høje class weights i outputtet

**Forbindelsen:** Ubalance → høje class weights → lyse diagonalfelter — alt hænger sammen og kan aflæses direkte fra outputtet.

---

## 7. sparse_categorical_crossentropy

**Forskellen på de to:**

Modellen outputter altid 35 tal (softmax). Loss-funktionen skal sammenligne det med det korrekte svar. Det korrekte svar kan gemmes på to måder:

```
categorical (klasse 18):
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

sparse (klasse 18):
18
```

Sparse fjerner bare nullerne — gemmer kun indekset for den korrekte klasse. Matematikken er identisk.

**Hukommelse:**
- categorical: 25.000 billeder × 35 tal = **875.000 tal**
- sparse: 25.000 billeder × 1 tal = **25.000 tal**

Besparelsen er præcis 35× — svarende til antallet af klasser. Categorical spilder plads på 34 nuller per billede som aldrig bruges til noget.

Derfor også `class_mode='sparse'` i `flow_from_directory` — den genererer heltalsindeks (0–34) i stedet for one-hot arrays.

---

## 8. Augmentering og train_accuracy

**Hvad er augmentering?**
Rotation, zoom, flip, shear på træningsbillederne — simulerer variation i den virkelige verden så modellen ser samme billede på mange forskellige måder. Gør modellen mere robust overfor billeder den ikke har set før.

**Hvorfor kun på train — ikke valid/test?**
Valid og test skal repræsentere virkeligheden præcist, billede 1 til 1. Augmenteres de, giver evalueringen et forkert billede af modellens faktiske ydeevne.

**Hvorfor er train_accuracy lavere end val_accuracy?**
Augmenteringen gør træningsbillederne sværere — modellen ser forvrængede versioner. Val-billederne er uforvanskede og nemmere at klassificere.
- Train accuracy: 0.83 | Val accuracy: 0.88 — normalt og et godt tegn
- Omvendt (train >> val) ville være tegn på overfitting
