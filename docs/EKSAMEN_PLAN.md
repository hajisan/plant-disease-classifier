# Eksamensplan — Fredag 12. juni kl. 13:15

**Format:** 30 min total = 5 min setup/karakter + **10 min præsentation** + **10–15 min spørgsmål**  
**Spørgsmål dækker:** pensum generelt + dit eksamensprojekt

---

## Hvad Jon siger om præsentationen (fra exam guide)

> Forbered en PowerPoint med:
> 1. Disposition
> 2. Kun overskrifter — **ingen brødtekst** (du skal ikke læse fra slides)
> 3. Screenshots fra udvalgte dele af koden
> 4. Screenshots fra appen / predictions
> 5. Grafik der hjælper censor med at forstå

> **Jon skriver direkte:** Gør alt hvad du kan for at være i godt humør på eksamensdagen. Det hjælper dig til at huske meget mere af det du allerede ved. God musik, en god ven med, en god morgenmad. Stol på at du er forberedt.

---

## Tirsdag 9. juni — Forstå alt i dybden

Mål: Du skal kunne forklare *hvert* emne med egne ord, ikke udenad.

### Blok 1 (formiddag): Curriculum-krav fra kursusdokumentet
Disse spørgsmål **vil** komme til eksamen — Jon har listet dem direkte:

- [ ] **DNN-model**: Hvad er input / output / vægte / bias / hidden layer?
- [ ] **Forward propagation**: Hvordan bevæger data sig fra input til output?
- [ ] **Summerings-funktion (Sigma)**: Formlen `z = Σ(xᵢ · wᵢ) + b` — hvad betyder hvert led?
- [ ] **Aktiveringsfunktion**: Hvad er ReLU? Hvad er Softmax? Hvorfor bruger vi dem?
- [ ] **Target og error**: Hvad er forskellen? Hvad er loss?
- [ ] **Backpropagation**: Gradient / learning rate / momentum / formel for ny vægt

### Blok 2 (eftermiddag): Projekt-specifikt
- [ ] **CNN vs DNN**: Hvorfor bruger vi en CNN til billeder? Hvad er conv-lag og max pooling?
- [ ] **ResNet50 og transfer learning**: Hvad er det? Hvorfor fryse lagene?
- [ ] **De tre træningskørsler**: Hvad gik galt, hvad lærte vi, hvad rettede vi?
- [ ] **Index-mismatch**: Hvad skete der, hvorfor, og hvordan løste vi det?
- [ ] **Class weighting**: Hvad gør det under backpropagation? Hvad sker der uden det?
- [ ] **Confusion matrix**: Hvad viser diagonalen? Hvilke klasser forventer vi klarer sig dårligst?
- [ ] **sparse_categorical_crossentropy**: Hvorfor ikke bare categorical_crossentropy?
- [ ] **Augmentering**: Hvorfor kun på train? Hvad sker der med train_accuracy?

---

## Onsdag 10. juni — Øv forklaring højt

Mål: Du skal kunne forklare alt *flydende uden at kigge* — som til en person der ikke kender ML.

- [ ] Gå gennem alle tirsdagens emner og forklar dem **højt** (evt. til dig selv eller en ven)
- [ ] Forbered og øv **præsentationen** (max 10 min):
  - Problem: Plantesygdomme er svære at identificere visuelt
  - Dataset: 35 klasser, 7 planter, ~25.000 billeder, kraftig ubalance
  - Arkitektur: ResNet50 → Flatten → Dense(30) → Dropout → Dense(30) → Dense(35, softmax)
  - Udfordringer: Index-mismatch, ubalance, ustabil første kørsel
  - Resultater: 87.82% test accuracy
  - Hvad vi ville gøre bedre: 224×224 input, fine-tuning, mere data til Rice
- [ ] Sørg for at **Gradio-appen virker** og model-filen er tilgængelig
- [ ] Test appen med et par billeder du kan bruge i demoen

---

## Torsdag 11. juni — Mock-eksamen + svagheder

Mål: Find de huller der stadig er, og luk dem.

- [ ] **Mock-eksamen**: Sæt en timer på 25 min og hold eksamen for dig selv
  - 10 min: Præsenter projektet som til censor
  - 15 min: Svar på tilfældige spørgsmål fra listen nedenfor
- [ ] Identificer de 2-3 emner du stadig er usikker på → fokuser på dem
- [ ] Gennemgå `EKSAMEN_REFLEKSIONER.md` en gang til for detaljer

### Spørgsmål Jon sandsynligvis stiller:
1. Forklar hvad backpropagation gør, og hvad en gradient er
2. Hvorfor sænkede I learning rate fra 0.001 til 0.0001?
3. Hvad er class weighting og hvornår bruger man det?
4. Hvad er forskellen på train og validation accuracy i jeres model?
5. Hvad er en CNN og hvad er forskellen på conv-lag og dense-lag?
6. Hvad er transfer learning og hvorfor er ResNet50 godt til denne opgave?
7. Hvad skete der med test accuracy i første forsøg og hvorfor?
8. Hvilke klasser klarer sig dårligst og hvorfor?
9. Hvad ville I gøre anderledes for at forbedre modellen?
10. Hvad er aktiveringssfunktionens rolle i et neuralt netværk?

---

## Fredag 12. juni — Rolig morgen

Mål: Ikke lære nyt — bare genopfriske og falde til ro.

- [ ] Læs `EKSAMEN_REFLEKSIONER.md` igennem én gang
- [ ] Kør appen og test at alt virker
- [ ] Notér de 3 vigtigste ting du vil fremhæve i præsentationen
- [ ] Mødt op i god tid (lokalet er på KEA)

---

## Pensum-overblik fra kurset (hvad Jon forventer du kender)

Fra "What is Machine Learning":
- **AI ⊃ Machine Learning ⊃ Deep Learning** — de er indlejrede delmængder
- **Supervised learning**: Træner på kendte input+output (classification, regression)
- **Unsupervised learning**: Finder mønstre uden labels (clustering, SOM)
- **Classification** = forudsig en kategori | **Regression** = forudsig en talværdi

Fra Jon's DNN Guide (de relevante dele for dit projekt):
- DNN-arkitektur: `Sequential()` → `Dense()` lag → compile → fit → evaluate
- CNN-arkitektur tilføjer: `Conv2D` → `MaxPool2D` → `Flatten` → `Dense`
- `ImageDataGenerator` med augmentering på train, kun `rescale=1./255` på valid/test
- `flow_from_directory` læser mapperne som klasser automatisk
- `model.evaluate(test_set)` returnerer loss + accuracy
- Confusion matrix: `y_pred = model.predict(test_set)` → sammenlign med `test_set.classes`

---

## Quick-reference: De vigtigste formler/tal

| Hvad | Værdi |
|------|-------|
| Input størrelse | 100×100 px, RGB |
| Antal klasser | 35 |
| Træningsbilleder | ~25.000 |
| Val accuracy | 87.85% |
| Test accuracy | 87.82% |
| Learning rate | 0.0001 (sænket fra 0.001) |
| Epochs | 20 |
| Mindste klasse | Rice_Brown_spot — 26 billeder |
| Største klasse | Tomato_Yellow_Leaf_Curl_Virus — 3.721 billeder |
| Ubalance-ratio | 1:143 |
| Custom head | Flatten → Dense(30, relu) → Dropout(0.2) → Dense(30, relu) → Dense(35, softmax) |
| Loss-funktion | sparse_categorical_crossentropy |
| Optimizer | Adam, lr=0.0001 |
