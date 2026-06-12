# Blok 1 — Curriculum-krav (Q&A)

> Kronologisk Q&A for hvert emne. Afsluttende konklusion opsummerer dine korrekte antagelser.

---

## 1. Hvad er en Deep Neural Network?

**Spørgsmål:** Hvad er en Deep Neural Network?

**Svar:** Er en måde at træne en model på i machine learning. Det kræver man har noget input, noget output, der er nogle vægte, noget bias og nogle hidden layers. Det er grundstenen for de sprogmodeller vi bruger i dag.

**Konklusion:**
Du havde alle de rigtige ingredienser. En DNN er en model med input-lag, skjulte lag og output-lag. "Deep" refererer til mange skjulte lag. Det er arkitekturen — ikke træningsmåden (det er backpropagation). Grundstenen for moderne sprogmodeller er korrekt.

---

## 2. Input

**Spørgsmål:** Hvad er input i en DNN — og hvad er input specifikt i dit projekt?

**Svar:** Input i mit projekt må være train-billederne herfra: dataset/bd_plant_diseases.v1i.folder/train — altså den data der kommer ind i maskinen.

**Opfølgning:** Input er ikke hele train-mappen — hvad er det mere præcist?

**Svar:** Et billede ad gangen — 100×100 pixels i RGB, altså 3 farvekanaler.

**Konklusion:**
Train-mappen er datasættet — men input til modellen er ét billede ad gangen, repræsenteret som pixelværdier. I projektet: 100×100 pixels × 3 farvekanaler (RGB), normaliseret til 0–1 via `rescale=1./255`.

---

## 3. Output

**Spørgsmål:** Hvad er output?

**Svar:** Output må vel være nogle tal, baseret på input, vægte og bias? Output er resultatet — sandsynligheden for at input er X?

**Konklusion:**
Præcist. Output er en sandsynlighedsfordeling over de 35 klasser. Modellen returnerer 35 tal der summer til 1 — ét per klasse. Den klasse med højest sandsynlighed er modellens forudsigelse. Implementeret som `Dense(len(folders), activation='softmax')`.

---

## 4. De 35 klasser

**Spørgsmål:** 35 klasser er antallet af hvad helt præcist?

**Svar:** Mit datasæt indelt i kategorier — altså 35 forskellige plantesygdomme?

**Opfølgning:** Kan det ikke også være fordi tomater og kartofler er fra samme plantefamilie?

**Svar:** Ja — de tilhører begge Solanaceae-familien, så bladene ligner hinanden og sygdommene manifesterer sig ens. Modellen ser kun pixels, ikke plantetype.

**Konklusion:**
35 unikke kombinationer af plante + sygdom fordelt på 7 planter. Tomat og kartoffel tilhører Solanaceae — Early/Late blight ser visuelt ens ud på begge, hvilket forvirrer modellen. Det er en grundlæggende begrænsning ved billedklassifikation: modellen ser kun billedet, ikke plantens kontekst.

---

## 5. Lag, neuroner og ResNet50

**Spørgsmål:** Hvorfor taler vi om lag? Hvorfor skjulte lag? Hvad er neuroner? Hvad er ResNet50?

**Svar:** En DNN er en model som træner i lag — for hvert lag bygger den en bedre forståelse af domænet. Skjulte lag er lagene inde i maskinen. Neuroner — det er som hjernens neuroner? ResNet50 — er det Resolution Network med 50 skjulte lag?

**Opfølgning:** ResNet står for Residual Network. 50-tallet?

**Svar:** 50-tallet er det totale antal lag — ikke 50 skjulte lag.

**Konklusion:**
Hvert lag lærer noget mere abstrakt end det forrige — tidlige lag: kanter og farver, sene lag: sygdomsmønstre. Skjulte lag kaldes skjulte fordi de hverken er input eller output. ResNet50 = Residual Network med 50 lag i alt, organiseret i residual blocks med skip connections der løser vanishing gradients.

---

## 6. Vægte

**Spørgsmål:** Hvad er vægte?

**Svar:** Vægte er noget der hænger på hver input — kan vi starte der?

**Opfølgning:** Præcis — men vægte sidder på forbindelsen, ikke på neuronen. Hvad sker der med vægtene under træning?

**Svar:** Jeg forestiller mig at vægten i starten er meget svingende, men jo mere modellen træner jo mere stabil bliver vægten.

**Opfølgning:** I dit projekt — hvad vil en høj vægt betyde?

**Svar:** I mit tilfælde vil det vel være at høj vægt er lys baggrund? Fordi blade oftest er grønne og mørke og sygdommene manifesterer sig som gule pletter? Hvad hvis det er omvendt i nogle tilfælde fra datasættet?

**Konklusion:**
En vægt sidder på forbindelsen mellem to neuroner. Høj vægt = stor indflydelse, lav = lille. Ved træningsstart er vægtene tilfældige. For hvert billede: forward propagation → loss → backpropagation → juster vægte en smule mod mindre fejl. Jo mere træning, jo mere stabile vægte. I projektet har modellen selv lært hvilke pixelværdier der er vigtige — vi bestemmer det ikke. ResNet50 har ~25 millioner prætrænede vægte — frosset. Kun custom head trænes.

---

## 7. Bias

**Spørgsmål:** Hvad er bias — hvad tror du det gør?

**Svar:** Bias må være en værdi der har en forudtagenhed for at tvinge modellen i en retning.

**Opfølgning:** Bias handler ikke om at tvinge — det er fleksibilitet. Hvad sker der uden bias?

**Svar:** En ting jeg skal have på plads — en neuron kan have mange input, hver forbindelse har en vægt og en bias?

**Opfølgning:** Næsten — bias er én værdi per neuron, ikke per forbindelse.

**Svar (konklusion fra dig):** Grunden til at man gerne vil have at en neuron altid kan aktiveres er netop fordi man gerne vil kunne træne på alle input der kommer. Hvis man ikke havde bias, ville inputs der ikke er stærke nok ikke aktivere neuronen, og dermed ville output ikke være retvisende.

**Konklusion:**
Bias er én fast ekstra værdi per neuron der altid lægges til Sigma — uanset hvad inputs er. Formlen: `z = Σ(xᵢ × wᵢ) + b`. Uden bias kan modellen kun lære funktioner der går igennem nul — med bias kan hvert neuron finde sin egen tærskel. Ligesom vægte starter bias tilfældigt og justeres under træning.

---

## 8. Hidden layers

**Spørgsmål:** Hvad er hidden layers — hvad gør de?

**Svar:** Som vi fik afklaret tidligere, så er det lagene mellem input og output. Er det her neuroner lever?

**Opfølgning:** Lag 1 har ikke direkte forbindelse til lag 10?

**Svar:** Lag 1 har forbindelse til næste lag — og dermed indirekte til lag 10 gennem lag 2-9. Tidlige lag er relative primitive og lærer kun dele af det fulde billede og senere lag kan faktisk lære af det fulde billede — lidt ligesom man skal kravle før man kan gå.

**Konklusion:**
Hidden layers er lagene mellem input og output — her lever neuronerne. Hvert lag er forbundet kun til det næste. Tidlige lag lærer simple features (kanter, farver), sene lag lærer komplekse mønstre (sygdomsmønstre). Alle lags vægte justeres i samme backpropagation-runde. I projektet: `Dense(30, relu)` → `Dense(30, relu)`.

---

## 9. Forward propagation

**Spørgsmål:** Hvad er forward propagation?

**Svar:** Det er den process der foregår når data bevæger sig fra input-laget og hele vejen til output-laget.

**Mit flow:**
1. x antal input
2. hidden layers
3. forbindelse til neuron inkl. vægte
4. neuronen har bias
5. output

**Konklusion:**
Rigtigt flow — med to tilføjelser: Sigma-beregningen (`z = Σ(x × w) + b`) og aktiveringsfunktionen sker inde i neuronen før output sendes videre. Output fra ét lag bliver input til næste lag. I projektet: 50 ResNet-lag + 2 hidden layers + output-lag — samme princip, mange gange.

---

## 10. Sigma (Σ) og aktiveringsfunktioner

**Spørgsmål:** Hvad er summerings-funktionen (Sigma)?

**Svar:** Summerings-funktionen er input ganget med vægten + bias. `z = Σ(x1 * w1) + b`. Hvad med ReLU?

**Opfølgning:** Sigma og aktiveringsfunktioner er to separate ting. Er Sigma altid brugt?

**Svar:** NÅÅÅ! Jeg troede sigmoid, relu, tanh og softmax var en enten-eller ting og det var dem der er de forskellige aktiveringsfunktioner. Så sigma sker og ud fra dét resultat bruges den valgte aktiveringsfunktion, som så bestemmer om neuronen aktiveres eller ej.

**Opfølgning:** Er sigma og sigmoid det samme?

**Svar:** Jeg har blandet sigma og sigmoid sammen. Sigma summerer input × vægte + bias. Og det gør den for ALLE input i ALLE lag — og aktiveringsfunktionen sker også ved alle input i alle lag.

**Konklusion:**
Sigma (Σ) og Sigmoid er to forskellige ting. Sigma er altid — ren matematik der summerer inputs × vægte + bias. Aktiveringsfunktionen vælges per lag: ReLU i skjulte lag, Softmax i output-laget. For hvert neuron i hvert lag: `z = Σ(x × w) + b → aktiveringsfunktion(z) → output`.

---

## 11. Target og error

**Spørgsmål:** Hvad er target og error?

**Svar:** Target er det forventede output og error er differensen. Så hvis target er 1 og error er 0,5, skal vægte og bias justeres så næste gang lander modellen tættere på 1, f.eks. 0,65 og sådan fortsætter det indtil man er så tæt på 1 som muligt.

**Konklusion:**
Præcist. Target = det korrekte svar (label fra datasættet). Error/Loss = forskellen mellem output og target, målt via `sparse_categorical_crossentropy`. Jo lavere loss, jo tættere er modellen på korrekte svar. I projektet faldt val loss fra 1.70 → 0.38 over 20 epochs.

---

## 12. Backpropagation, gradient, learning rate og momentum

**Spørgsmål:** Hvad er backpropagation?

**Svar:** Det er den process der sker — ud fra val loss justeres alle vægte og bias baglæns igennem hvert eneste lag. Det gør at modellen næste gang ved forward propagation har en lavere val loss og derfor er mere præcis.

**Spørgsmål:** Hvad er gradient?

**Svar:** Er det skalaen for om hvilken retning vægte og bias skal justeres?

**Spørgsmål:** Hvad er learning rate?

**Svar:** Jeg vil sige at learning rate er hastigheden i hvor meget modellen lærer pr input til output — men det er nok ikke helt præcist.

**Spørgsmål:** Hvad er momentum?

**Svar:** Det må være at modellen bruger det forrige til at skabe momentum for at give en bedre træning.

**Afsluttende formulering (eksamensniveau):**
> *"Backpropagation er en process som indeholder flere delelementer: gradient, learning rate og momentum. Det kan ses overordnet som at resultatet er med til at bestemme hvilken retning vægte og bias skal justeres for at vi får en mindre val loss. Gradient indeholder retning og størrelse — retning bestemmer om vægten skal op eller ned, størrelse bestemmer hvor meget. Learning rate er hvor store skridt vægtene justeres med ved hver backpropagation-runde — høj lr er hurtig men ustabil, lav lr er langsom men stabil. Momentum husker hvilken retning vægten skulle justeres sidst og fortsætter i den retning. Kulminationen er at disse delelementer udgør backpropagation — vægte og bias bliver justeret ved at beregne præcist hvor meget hver enkelt bidrog til fejlen og justere dem proportionalt."*

**Konklusion:**
Fuldstændig korrekt. Gradient = retning + størrelse. Learning rate = skridt-størrelse per runde (i projektet sænket fra 0.001 → 0.0001 pga. ustabil træning). Momentum = husker forrige retning (bold-på-bakke: ruller forbi lokale minima). Begge — vægte og bias — justeres i backpropagation.

---

## 13. Logiske gates og hvorfor hidden layers findes

**Spørgsmål:** Hvad er en gate?

**Svar:** Gates er regler med binære inputs og ét binært output — alt er enten 0 (slukket/låst) eller 1 (tændt/åben).

**Spørgsmål:** Hvad er AND-gate?

**Svar:** AND-gate kræver at begge inputs er 1 for at output er 1. `0,0` giver 0 og `1,1` giver 1 — alle andre kombinationer giver altid 0.

**Opfølgning:** "Begge inputs skal være ens" er ikke helt præcist — det handler om at begge skal være 1, ikke blot ens (for `0,0` er de også ens men output er 0).

**Spørgsmål:** Hvad er OR-gate?

**Svar:** OR-gate kræver blot at ét input er 1. Det er kun `0,0` der giver 0 — alle andre kombinationer giver 1.

**Spørgsmål:** Hvad er XOR-gate?

**Svar:** XOR kan kun give output 1 hvis inputs er *forskellige*. `0,0` = 0, `1,1` = 0 — men `0,1` og `1,0` giver begge 1.

**Spørgsmål:** Bruger et neuralt netværk disse gates direkte?

**Svar:** Nej — gates er et tankeeksperiment der illustrerer hvad et enkelt neuron kan og ikke kan.

**Spørgsmål:** Hvad har gates med neuroner at gøre?

**Svar:** Et enkelt neuron = én ret linje der adskiller 0'er fra 1'er. AND og OR er lineært separable — du kan tegne én ret linje der adskiller dem. XOR er ikke lineært separabelt — `(1,0)` og `(0,1)` sidder i modsatte hjørner, og ingen enkelt ret linje kan adskille dem fra `(0,0)` og `(1,1)`.

**Spørgsmål:** Hvad er løsningen på XOR-problemet?

**Svar:** Et hidden layer. I stedet for én ret linje fra A til B kombinerer man flere rette linjer — A til B til C osv. — der tilsammen håndterer komplekse mønstre. Gates er ikke selve målet, men det simpleste eksempel der beviser at ét lag ikke er nok.

**Konklusion:**
Gates er regler med binære inputs og outputs. Et enkelt neuron svarer til én ret linje — det kan lære AND og OR fordi de er lineært separable, men ikke XOR. XOR kræver et hidden layer fordi man behøver *kombinationen* af flere rette linjer, ikke buede linjer. Det er den historiske grund til at hidden layers overhovedet eksisterer. I projektet er det ikke XOR der løses, men princippet er det samme: 25 millioner linjer (ResNet50) kombineret med custom head kan adskille 35 klasser af plantesygdomme.

**Røde tråd:** Gates → XOR-problemet → hidden layers → deep neural networks → ResNet50.

**Analogier:**
- AND-gate = dør med to låse — begge nøgler skal bruges, mangler én går det ikke
- OR-gate = dør der åbner med én af to nøgler — kun låst hvis ingen nøgler bruges
- XOR-gate = lyssystem med to kontakter til samme pære — de skal være uenige for at lyset er tændt
- Et neuron = én ret linje i input-rummet
- Hidden layer = flere rette linjer der arbejder sammen og håndterer det én linje ikke kan
