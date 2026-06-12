# Eksamensforberedelse — Tirsdag 9. juni

> Levende dokument. Opdateres løbende med Q&A, egne formuleringer og vigtige pointer.

---

## Fagordsliste

| Fagord | Kort forklaring |
|--------|----------------|
| **DNN** | Deep Neural Network — en model med mange lag der lærer hierarkisk |
| **Input** | Data der sendes ind i modellen (ét billede ad gangen, 100×100 px RGB) |
| **Output** | Sandsynlighedsfordeling over klasser — modellens svar |
| **Lag (layer)** | Et niveau i netværket. Hvert lag lærer mere abstrakte features end det forrige |
| **Skjult lag (hidden layer)** | Lag mellem input og output — inde i maskinen, ikke synlig udefra |
| **Neuron** | Grundenhed i netværket. Beregner `z = Σ(input × vægt) + bias` |
| **Vægt (weight)** | Talværdi på forbindelsen mellem to neuroner — justeres under træning |
| **Bias** | Ekstra talværdi per neuron — forskyder aktiveringen uafhængigt af input |
| **Forward propagation** | Data flyder fremad fra input til output lag for lag |
| **Aktivering (activation)** | Funktion der bestemmer om/hvor meget en neuron "fyrer" |
| **ReLU** | Aktiveringsfunktion: `max(0, x)` — bruges i skjulte lag |
| **Softmax** | Aktiveringsfunktion der konverterer output til sandsynligheder der summer til 1 |
| **Backpropagation** | Fejlsignal sendes baglæns → vægte justeres |
| **Gradient** | Angiver retning og størrelse af vægtopdatering |
| **Learning rate** | Hvor store skridt der tages under vægtopdatering |
| **Momentum** | Husker tidligere gradienter — giver mere stabil træning |
| **Loss** | Fejlen mellem modellens forudsigelse og det korrekte svar |
| **Epoch** | Ét gennemløb af hele træningsdatasættet |
| **CNN** | Convolutional Neural Network — DNN designet til billeder |
| **Conv-lag** | Lag der scanner billede med filtre og finder lokale mønstre |
| **Max Pooling** | Reducerer billedstørrelse ved at beholde det højeste signal i hvert område |
| **ResNet50** | Residual Network med 50 lag — pretrænet CNN brugt som base i projektet |
| **Residual connection** | Skip connection der springer lag over — løser vanishing gradients |
| **Transfer learning** | Genbruge en pretrænet models vægte til et nyt problem |
| **Class weighting** | Giver sjældne klasser højere vægt under træning for at modvirke ubalance |
| **Softmax** | Output-aktiveringsfunktion → sandsynligheder der summer til 1 |
| **Confusion matrix** | Tabel der viser korrekte og forkerte forudsigelser per klasse |
| **Augmentering** | Kunstig variation af træningsbilleder (rotation, zoom) → mere robust model |

---

## Status

- [ ] Blok 1: Curriculum-krav (DNN-grundbegreber)
- [ ] Blok 2: Projekt-specifikt

---

## Blok 1 — Curriculum-krav

### ✅ Hvad er en Deep Neural Network?

**Din formulering:** En DNN har input, output, vægte, bias og hidden layers. Det er grundstenen for sprogmodeller.

**Korrektion:** En DNN er selve *arkitekturen/strukturen* — ikke en træningsmåde. Træning sker via backpropagation bagefter.

**Komplet svar til eksamen:**
- En DNN er en model med input-lag, skjulte lag og output-lag
- "Deep" = mange skjulte lag (ét lag er bare et neural network)
- Data flyder fremad ét lag ad gangen — det kalder vi **forward propagation**
- Hvert neuron: `z = Σ(xᵢ · wᵢ) + b` → sendes through aktiveringsfunktion
- I projektet: ResNet50 er en DNN med 50 lag — bogstaveligt "deep"
- Grundstenen for moderne sprogmodeller ✅

---

### ✅ Input

- Input er ét billede ad gangen, repræsenteret som pixelværdier
- I projektet: 100×100 pixels × 3 farvekanaler (RGB), normaliseret til 0–1 via `rescale=1./255`
- Datasættet (train-mappen) er samlingen af al input — men modellen ser ét billede ad gangen

---

### ✅ Output

- Output er en **sandsynlighedsfordeling over de 35 klasser**
- Modellen returnerer 35 tal der summer til 1 (100%) — ét tal per klasse
- Den klasse med højest sandsynlighed er modellens forudsigelse
- Implementeret som `Dense(len(folders), activation='softmax')` — `len(folders)` tælles automatisk til 35

---

### ✅ De 35 klasser

- 35 unikke kombinationer af **plante + sygdom** fordelt på 7 planter: Cauliflower, Corn, EggPlant, Potato, Rice, Tomato, Wheat
- Tomat og kartoffel tilhører samme plantefamilie (Solanaceae) → Early/Late blight ser visuelt ens ud på begge → modellen forveksler dem
- Modellen ser kun pixels, ikke hvilken plante det er — det er en grundlæggende begrænsning ved billedklassifikation

---

### ✅ Lag, neuroner og ResNet50

**Hvorfor lag?**
- Hvert lag lærer noget mere abstrakt end det forrige
- Tidlige lag: kanter og farver → mellemlag: teksturer og former → sene lag: sygdomsmønstre
- Uden lag ville modellen ikke kunne bygge hierarkisk forståelse op

**Hvorfor skjulte lag?**
- Kaldes skjulte fordi de hverken er input eller output — de er inde i maskinen, ikke synlige udefra
- Input og output er synlige, alt imellem er skjult

**Forward propagation**
- Input der flyder fremad lag for lag indtil det bliver til output
- Hvert neuron: modtager inputs → beregner `z = Σ(input × vægt) + bias` → sender videre through aktiveringsfunktion

**Neuroner**
- Inspireret af hjernens neuroner
- Kunstigt neuron: modtag inputs → beregn sum → send videre (evt. through aktivering)
- Beregningen dykker vi ned i under vægte og bias

---

### ✅ Vægte (weights)

- En vægt sidder på **forbindelsen mellem to neuroner** (ikke på neuronen selv)
- Bestemmer hvor meget ét neuron skal påvirke det næste — høj vægt = stor indflydelse
- Ved træningsstart er vægtene **tilfældige**
- For hvert billede: forward propagation → beregn loss → backpropagation → juster vægte en smule mod mindre fejl
- Jo mere træning, jo mere stabile og korrekte vægte
- I projektet: lyse pixels får højere vægt end mørke fordi sygdomme typisk manifesterer sig som lyse/gule pletter på grønne blade
- ResNet50 har ~25 millioner prætrænede vægte — frosset. Kun custom head trænes
- **Vægte definerer modellens mønstergenkendelse**

---

### ✅ Bias

- Én værdi per neuron (ikke per forbindelse)
- Formlen for ét neuron: `z = Σ(xᵢ × wᵢ) + b`
- Bias er en fast ekstra værdi der altid lægges til — uanset hvad inputs er
- Giver neuronen en grundindstilling for hvornår den aktiverer:
  - `b` høj → aktiverer lettere
  - `b` lav/negativ → aktiverer sværere
- **Din formulering:** *"Grunden til at man gerne vil have at en neuron altid kan aktiveres er netop fordi man gerne vil kunne træne på alle input der kommer. Hvis man ikke havde bias, ville inputs der ikke er stærke nok ikke aktivere neuronen, og dermed ville output ikke være retvisende."*
- **Uden bias:** neuroner med svage inputs aktiverer aldrig → output bliver ikke retvisende
- **Med bias:** alle inputs kan bidrage → netværket kan lære komplekse mønstre med forskellige tærskler
- Ligesom vægte starter bias tilfældigt og justeres under træning via backpropagation
- `z` er resultatet af beregningen *inden* aktiveringsfunktionen (pre-activation)

---

### ✅ Hidden layers

- Lagene mellem input og output — her lever neuronerne
- Hvert lag er forbundet kun til det næste lag (ikke direkte til lag 10 fra lag 1 — men indirekte via alle lag imellem)
- *Undtagelse:* ResNet50's skip connections hopper over lag — men i custom head er det standard forbindelser
- Alle lags vægte justeres i samme backpropagation-runde — de specialiserer sig naturligt:
  - Tidlige lag: simple features (kanter, farver) — **primitive**
  - Mellemlag: teksturer og former
  - Sene lag: komplekse mønstre (sygdomsmønstre på blade)
- **"Man skal kravle før man kan gå"** — sene lag kan kun lære komplekse mønstre fordi tidlige lag allerede har fundet de simple features
- I projektet (custom head): `Dense(30, relu)` → `Dense(30, relu)` — to hidden layers med 30 neuroner hver

---

### ✅ Forward propagation

Data bevæger sig fremad fra input til output — lag for lag.

**Flowet:**
1. Input (billede som pixelværdier)
2. Forbindelser med vægte
3. Neuron beregner: `z = Σ(x × w) + b`
4. Aktiveringsfunktion (ReLU i skjulte lag, Softmax i output-lag)
5. Output sendes videre som input til næste lag
6. Gentages lag for lag indtil output-laget

**Nøglepunkt:** Output fra ét lag bliver input til næste lag.

**Diagram — hvad sker inde i ét neuron:**
```
                    INDE I NEURONEN
    ┌─────────────────────────────────────────┐
    │                                         │
x1 ──× w1 ──┐                                │
             │                                │
x2 ──× w2 ──┼──→  Σ = z  ──→  ReLU(z)  ──→ output ──→ næste lag
             │                                │
x3 ──× w3 ──┘                                │
             +b (bias)                        │
    └─────────────────────────────────────────┘
```

I projektet: 50 ResNet-lag + 2 hidden layers + output-lag — samme princip, mange gange.
Screenshot fra dnn.jakup.dk viser det perfekt: inputs → vægte → `Σ 1.9059` → Sigmoid → `0.8706`

---

### ✅ Sigma (Σ) og aktiveringsfunktioner

**Vigtig skelnen:**
- **Σ (Sigma)** = det græske bogstav for "sum" — ren matematik, sker altid
- **Sigmoid** = en specifik aktiveringsfunktion — ikke det samme som Sigma!

**Flowet for hvert neuron i hvert lag:**
```
z = Σ(x × w) + b  →  aktiveringsfunktion(z)  →  output
```

Sigma sker altid. Aktiveringsfunktionen vælges per lag.

**Aktiveringsfunktioner:**
| Funktion | Bruges til | Hvad den gør |
|----------|-----------|--------------|
| **ReLU** | Skjulte lag | `max(0, z)` — sender z videre hvis positiv, ellers 0 |
| **Softmax** | Output-lag (multi-class) | Sandsynligheder der summer til 1 |
| **Sigmoid** | Output-lag (binær) | Output mellem 0 og 1 |
| **TanH** | Skjulte lag (ældre) | Output mellem -1 og 1 |

**I projektet:** ReLU i de to hidden layers, Softmax i output-laget.

**Sker det i alle lag?** Ja — for hvert neuron i hvert lag sker Sigma + aktivering. Millioner af gange per billede.

---

### ✅ Target og Error (Loss)

- **Target** = det korrekte svar — label fra datasættet (f.eks. klasse 7 = `Corn_Common_rust`)
- **Error/Loss** = forskellen mellem modellens output og target
- Loss-funktionen i projektet: `sparse_categorical_crossentropy`
- Jo lavere loss, jo tættere er modellen på korrekte svar
- Loss sendes baglæns via backpropagation → vægte og bias justeres mod lavere fejl
- I projektet: val loss faldt fra **1.70 → 0.38** over 20 epochs

---

### ✅ Backpropagation, gradient, learning rate og momentum

**Backpropagation:**
- Fejlen (loss) sendes baglæns igennem alle lag
- Beregner præcist hvor meget hver enkelt vægt bidrog til fejlen og justerer dem proportionalt
- Indeholder tre del-elementer: gradient, learning rate og momentum

**Gradient:**
- Angiver to ting: retning og størrelse
- Retning: skal vægten op eller ned for at give mindre fejl?
- Størrelse: hvor meget skal den justeres?
- Stor gradient = vægten bidrog meget til fejlen → stor justering

**Learning rate (η):**
- Hvor store skridt vægtene justeres med per backpropagation-runde
- Høj lr → hurtig læring men ustabil (overshoot)
- Lav lr → langsom men stabil
- I projektet: sænket fra `0.001` → `0.0001` fordi class weights gjorde træningen ustabil

**Momentum (α):**
- Husker hvilken retning vægten blev justeret sidst og fortsætter lidt i den retning
- Analogi: en bold der ruller ned ad en bakke — uden momentum stopper den i første lille hul (lokalt minimum). Med momentum har den fart nok til at rulle forbi og finde bunden (globalt minimum)
- Undgår at modellen sidder fast i lokale minima
- Adam-optimizeren inkluderer momentum automatisk (β₁=0.9)

**Vigtigt:** Både **vægte og bias** justeres i backpropagation — begge starter tilfældigt, begge opdateres via gradient, learning rate og momentum.

**Din formulering (eksamensniveau):**
> *"Backpropagation er en process som indeholder flere delelementer: gradient, learning rate og momentum. Det kan ses overordnet som at resultatet er med til at bestemme hvilken retning vægte og bias skal justeres for at vi får en mindre val loss. Gradient indeholder retning og størrelse — retning bestemmer om vægten skal op eller ned, størrelse bestemmer hvor meget. Learning rate er hvor store skridt vægtene justeres med ved hver backpropagation-runde. Momentum husker hvilken retning vægten skulle justeres sidst og fortsætter i den retning. Kulminationen er at disse delelementer udgør backpropagation — vægte bliver justeret ved at beregne præcist hvor meget hver enkelt vægt bidrog til fejlen og justere dem proportionalt."*

**Formel for ny vægt:**
```
w(n+1) = w(n) + α * w(n-1) + η * δ(n) * y
```
- `w(n)` = nuværende vægt
- `α * w(n-1)` = momentum-leddet
- `η * δ(n) * y` = learning rate × gradient × output

**ResNet50**
- **Res**idual **Net**work — ikke Resolution Network
- Designet specifikt til billedklassifikation (CNN-arkitektur)
- Det specielle: **residual connections (skip connections)** — forbindelser der springer lag over → løser *vanishing gradients* i dybe netværk
- 50 = totalt antal lag (ikke 50 skjulte lag) — alle conv-lag organiseret i residual blocks
- Struktur: 1 indledende conv-lag → 48 conv-lag i residual blocks → globalt pooling → **din custom head ovenpå**
- ResNet50 er feature-extractoren, din custom head er klassifikatoren

---

## Blok 2 — Projekt-specifikt

*(udfyldes løbende)*
