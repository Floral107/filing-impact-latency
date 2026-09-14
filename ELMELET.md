# Elmélet — a projekt mögötti gondolatmenet, lépésről lépésre

Ez a dokumentum azt magyarázza el, **miért** néz ki a projekt úgy, ahogy.
A `SPEC.md` a döntéseket rögzíti, a `NOTES.md` a mérési naplót vezeti, ez pedig
az elméletet adja — nulláról felépítve, előfeltevések nélkül.

## Hogyan olvasd

| Ha ez érdekel | Ugorj ide |
|---|---|
| Mit mérünk egyáltalán | [0. A kérdés](#0-a-kérdés-mit-jelent-hogy-késleltetés) |
| Miért van minden gyökjellel tele | [1.3 A bolyongás](#13-a-véletlen-bolyongás-és-a-gyök-szabály) |
| Mi az az abnormális hozam | [2. Az eseményelemzés gépezete](#2-az-eseményelemzés-gépezete) |
| Miért nehéz a `t0` | [3. Az időbélyeg](#3-q1-az-időbélyeg-kérdés) |
| Honnan jön a `k = 3,34` | [5.4 Kalibráció](#54-a-k-kalibrálása-placebo-ablakokon) |
| Cenzorálás, hazard, Kaplan–Meier | [7. Túléléselemzés](#7-q5q7-cenzorálás-és-túléléselemzés) |
| Hogy lett az eredmény az, ami | [9. Miért az in-session minta](#9-miért-az-in-session-minta-a-válasz) |
| Csak egy fogalom kell | [10. Fogalomtár](#10-fogalomtár) |

A képletek nem díszek: mindegyikhez tartozik egy kiszámolt szám ebből a projektből.

---

## 0. A kérdés: mit jelent, hogy „késleltetés"?

Egy cég 16:05-kor kiadja a gyorsjelentését. A tankönyvi (hatékony piac) válasz az,
hogy az ár **azonnal** beárazza: egyetlen ugrás, és kész. A valóságban nem ez történik —
a Bernard–Thomas-féle *post-earnings announcement drift* (PEAD) óta tudjuk, hogy
az információ egy része **később** épül be az árba.

A projekt kérdése nem az, hogy *merre* megy az ár (irány), és nem az, hogy *mennyit*
(magnitúdó). Hanem:

> **Mennyi idő telik el a hír megérkezése (`t0`) és aközött, hogy az ár elmozdulása
> ténylegesen megtörténik?**

És nem egyetlen számot akarunk, hanem **eloszlást** az eltelt idő fölött: mekkora
eséllyel oldódik meg egy óra alatt, három óra alatt, egyáltalán soha.

Ez három nehézségbe ütközik, és a dokumentum többi része lényegében ez a három:

1. **Az „elmozdulás" nem látszik közvetlenül.** Az ár mindig mozog. Szét kell választani
   azt, ami a piac egészéből jön, azt, ami a cég saját zaja, és azt, ami a hír.
   → [1.](#1-alapok-hozam-szórás-bolyongás) és [2.](#2-az-eseményelemzés-gépezete) fejezet.
2. **A „megtörtént" definíció kérdése.** Mikor mondjuk azt, hogy „na most történt meg"?
   Ez a projekt legfontosabb tervezési döntése, és az első verziója rossz volt.
   → [4.](#4-q3-mi-számít-a-hatásnak) és [5.](#5-q4-mi-a-késleltetés--és-miért-nem-az-eredeti-definíció) fejezet.
3. **Sok eseménynél soha nem történik semmi.** Ezt nem lehet hiányzó adatként
   kezelni, és kidobni sem. → [7.](#7-q5q7-cenzorálás-és-túléléselemzés) fejezet.

---

## 1. Alapok: hozam, szórás, bolyongás

Ha ezek megvannak, ugorj a 2. fejezetre.

### 1.1 Hozam

A **napi hozam** az ár relatív változása:

$$r_t = \frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - 1$$

100 → 103 az $r = 0{,}03$, azaz +3%. A kódban ez egyetlen sor
([abnormal.py](src/event_latency/labels/abnormal.py), `returns()`): `bars["close"].pct_change()`.

Miért hozammal dolgozunk, és nem árral? Mert az ár szintje cégenként értelmetlenül
különbözik — egy 8 dolláros és egy 800 dolláros részvény 1 dolláros mozgása nem
ugyanaz az esemény —, a hozam viszont összehasonlítható, és ami itt a lényeg:
nagyjából **stacionárius**, azaz nincs trendje, és a szórása értelmezhető állandóként.

> **Apró pontatlanság, tudatosan vállalva.** A napi hozamokat később **összeadjuk**
> (`CAR = cumsum(AR)`), pedig a hozamok valójában *szorzódnak*: két egymást követő
> +3% nem +6%, hanem +6,09%. A pontosan összeadható mennyiség a log-hozam,
> $\ln(P_t/P_{t-1})$. Az eseményelemzési irodalom mégis az egyszerű hozamok összegét
> használja, mert néhány százalékos mozgásoknál az eltérés másodrendű (a fenti
> példában 0,09 százalékpont), és mert az összeg így közvetlenül azt jelenti:
> „mennyivel tért el a tényleges a normálistól".

### 1.2 Szórás, eloszlás, z-érték

A **szórás** ($\sigma$, „szigma") azt méri, mennyire szóródnak a napi hozamok az
átlaguk körül. Ha egy részvény napi abnormális hozamainak szórása 2%, az azt jelenti,
hogy egy tipikus nap ±2% körüli eltérést hoz — hír nélkül is, pusztán a napi
kereskedés zajából.

Ez a projekt egyik alapszáma. Mért értékek 887 eseményen (`NOTES.md`, Phase 2 / 1. lépés):

| | p10 | p25 | **medián** | p75 | p90 |
|---|---|---|---|---|---|
| napi reziduális szórás | 1,16% | 1,56% | **2,37%** | 3,64% | 5,92% |

A **z-érték** az, hogy hány szórásnyi egy megfigyelt mozgás: $z = x / \sigma$.
Egy 4,7%-os abnormális hozam egy 2,37%-os szórású részvénynél $z \approx 2$.
Normális eloszlás mellett $|z| \ge 2$ nagyjából **4,6%** valószínűségű — azaz
„ritka, de nem döbbenetes".

Ezt a *pontonkénti* 4,6%-ot tartsd fejben, mert az [5.4-ben](#54-a-k-kalibrálása-placebo-ablakokon)
kiderül, hogy útvonalra alkalmazva végzetesen félrevezet.

### 1.3 A véletlen bolyongás és a gyök-szabály

**Ez a projekt legfontosabb egyenlete.** Ha egyetlen dolgot viszel el innen, ez legyen az.

Tegyük fel, hogy egy részvény napi abnormális hozamai függetlenek egymástól, és
mindegyik szórása $\sigma$. Mekkora a **20 nap alatt felhalmozódott** eltérés szórása?

A kulcs, hogy **a varianciák adódnak össze, nem a szórások**:

$$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) \quad \text{(független } X, Y \text{ esetén)}$$

Tehát $n$ napra $\mathrm{Var} = n\sigma^2$, és mivel a szórás a variancia gyöke:

$$\boxed{\;\sigma(n) = \sigma\sqrt{n}\;}$$

Számmal, $\sigma = 2\%$ mellett:

| ablak | felhalmozott zaj $\sigma\sqrt{n}$ |
|---|---|
| 1 nap | 2,0% |
| 5 nap | 4,5% |
| 20 nap | **8,9%** |
| 60 nap | 15,5% |

**Amit ez jelent.** Ha az ablakot 20-ról 60 napra hosszabbítod — háromszorozod —,
a zaj csak $\sqrt{3} = 1{,}73$-szorosára nő. Ez elsőre jó hírnek hangzik.
A rossz hír a másik oldalon van:

> **A zaj $\sqrt{n}$ szerint halmozódik. A valódi hatás nem halmozódik, mert
> a hír egyszer érkezik.**

Ha egy gyorsjelentés 4%-ot ér, az 4% marad akkor is, ha 5 napig nézed, és akkor is,
ha 60-ig. A zaj viszont közben 4,5%-ról 15,5%-ra nő. A **jel-zaj arány**:

$$\text{SNR}(n) = \frac{\text{hatás}}{\sigma\sqrt{n}} \qquad \Rightarrow \qquad 1/\sqrt{n} \text{ szerint romlik}$$

Ez egyetlen mondatban megindokolja a [6. fejezet](#6-q6-miért-20-kereskedési-nap)
horizontválasztását, és ez a magyarázata annak, hogy miért nem segít „hosszabban nézni".

**A mérés ezt igazolta.** 887 valódi eseményen a $|CAR_H| / (\sigma\sqrt{H})$ arány
mediánja $H = 20$-nál **0,75**. Magyarul: **a tipikus 8-K esemény 20 napos
összhatása kisebb, mint a saját felhalmozott zajának egyetlen szórása.**
Ugyanakkor a *0. napi* reakció tisztán látszik: medián $|AR_0| = 3{,}34\%$,
ami 1,35 napi szórás.

> **A jel ott van a 0. napon, és utána betemeti a zaj.** Ez a mondat előre
> megjósolja a projekt teljes végkifejletét — lásd a [9. fejezetet](#9-miért-az-in-session-minta-a-válasz).

### 1.4 Amit az 1. fejezetből vinni kell

1. A varianciák adódnak össze, a szórások gyökösen nőnek.
2. A zaj nő az idővel, a jel nem.
3. Ezért minden küszöbnek **idővel szélesednie kell** — különben egy hosszabb
   ablakon automatikusan több hamis riasztás keletkezik.

---

## 2. Az eseményelemzés gépezete

### 2.1 Miért nem használható a nyers hozam

Ha egy részvény 3%-ot emelkedik azon a napon, amikor az egész piac 3%-ot emelkedett,
akkor a részvény **nem reagált semmire**. A megfigyelt hozam két teljesen különböző
dologból áll: a piac egészének mozgásából, és abból, ami magával a céggel történt.
Minket kizárólag a második érdekel.

### 2.2 A piaci modell: mit csinál valójában a regresszió

A szétválasztás eszköze a **piaci modell** (market model). Az esemény *előtti*
ablakon — a `t0`-hoz képest a −250. és −30. kereskedési nap között — lefuttatunk
egy sima OLS (legkisebb négyzetek) regressziót:

$$r_{i,t} = \alpha_i + \beta_i \, r_{m,t} + \varepsilon_{i,t}$$

ahol $r_{i,t}$ a részvény, $r_{m,t}$ a piaci index (nálunk SPY) napi hozama.

**Mit csinál egy regresszió, szemléletesen.** Rajzold fel a napi pontokat: vízszintesen
a piac hozama, függőlegesen a részvényé — kb. 220 pont. A regresszió az az egyenes,
ami a lehető legközelebb megy az összes ponthoz (a függőleges eltérések
négyzetösszegét minimalizálja). Ennek az egyenesnek

* a **meredeksége** a $\beta_i$: ha a piac 1%-ot mozdul, a részvény tipikusan
  $\beta$ százalékot. Képlettel $\beta = \mathrm{Cov}(r_i, r_m) / \mathrm{Var}(r_m)$.
* a **tengelymetszete** az $\alpha_i$: a szisztematikus eltolás, az a napi hozam,
  amit a részvény akkor is hoz, ha a piac nem mozdul.
* a **függőleges eltérés** minden egyes pontnál az $\varepsilon_{i,t}$ reziduum:
  az, amit a piac *nem* magyaráz meg.

Két további szám jön ki, és mindkettőre szükségünk lesz:

* $R^2$ — a részvény hozamvarianciájának hányadát magyarázza a piac. A mért
  **medián $R^2 = 0{,}11$**. Vagyis ezeknél a közepes kapitalizációjú cégeknél
  a napi mozgás **89%-a idioszinkratikus**, azaz saját zaj. Ez az oka annak, hogy a
  [zajsávot részvényenként](#53-a-megoldás-abszolút-sáv) kell mérni, nem egy piaci
  átlagból venni.
* **reziduális szórás** — ez az a $\sigma_i(1)$, amit az 1.3-ban használtunk.
  A kódban `ddof=2`-vel számoljuk, mert **két paramétert** ($\alpha$ és $\beta$)
  már „elköltöttünk" ugyanerre az adatra; enélkül a szórás lefelé torzítana.

### 2.3 Abnormális hozam (AR) és kumulált abnormális hozam (CAR)

Az esemény körül **nem** illesztünk újra. A már becsült paraméterekkel megjósoljuk,
mennyi *lett volna* a hozam, ha semmi nem történik, és a maradékot nevezzük
**abnormális hozamnak**:

$$AR_{i,t} = r_{i,t} - (\hat\alpha_i + \hat\beta_i \, r_{m,t})$$

Ez az **ellentényezős** (counterfactual) gondolat: „a tényleges hozam mínusz az,
amit a piac önmagában megmagyaráz". A **kumulált abnormális hozam** ennek az
összege az esemény óta:

$$CAR(0,\tau) = \sum_{s=0}^{\tau} AR_{i,s}$$

Ez a `CAR` görbe a projekt egyetlen igazi mérőeszköze. **Minden címke ebből készül.**

### 2.4 Kiszámolva: PENN, 2025-05-08

A `NOTES.md` valós példája. A becslési ablakon illesztve, SPY-jal szemben:

| paraméter | érték | olvasata |
|---|---|---|
| $\alpha$ | +0,000019/nap | ≈ +0,5%/év szisztematikus eltolás |
| $\beta$ | 1,6098 | a piacnál ~60%-kal hevesebben mozog |
| reziduális szórás | 3,11%/nap | ez a $\sigma_i(1)$ |
| $R^2$ | 0,170 | a piac a mozgás 17%-át magyarázza |

A 0. napon a nyers hozam **−2,67%**, a piac **+0,70%** volt. A modell jóslata:

$$\hat r = 0{,}000019 + 1{,}6098 \times 0{,}0070 = +1{,}13\%$$

Tehát az abnormális hozam:

$$AR_0 = -2{,}67\% - (+1{,}13\%) = \mathbf{-3{,}80\%}$$

> **Figyeld meg, mekkora a különbség.** A nyers −2,67% több mint egy teljes
> százalékponttal **alulmondja** a rossz hírt, mert a részvényt közben a piaci
> emelkedés fölfelé húzta. Ez az egész eljárás létjogosultsága egyetlen példában.

És a folytatás, ami a projekt központi feszültségét mutatja: PENN 20 napos CAR-ja
**−10,87%**, a 20 napos zajpadlója viszont $3{,}11\% \times \sqrt{20} =$ **13,9%**.
**Az esemény kisebb, mint a saját zaja.** És PENN ebben tipikus, nem kivétel.

### 2.5 Miért −30-nál áll le a becslési ablak

Hogy az esetleges információszivárgás vagy előzetes árazás („run-up") ne kerüljön bele
az $\alpha, \beta$ becslésbe. Ha beleférne, a modell megtanulná **normálisnak**
tekinteni az eseményhez tartozó mozgást, és a reziduum pont azt tüntetné el,
amit mérni akarunk.

Ez egy általános elv, és a dokumentumban még visszatér: **a normát mindig olyan
adatból kell becsülni, amit a vizsgált jelenség nem szennyezett.**

### 2.6 Miért kell osztalék- és split-korrigált ár

Egy 2:1 részvényfelaprózásnál a nyers ár feleződik. Ez nyers áron **−50%-os
„hozamnak"** látszik: egyetlen napon akkora abnormális hozamot generálna, ami
minden zajsávot áttör, és a címkéző azonnal „hatást" jelezne.

> Korrigálatlan adaton a pipeline **nem hibát dobna, hanem magabiztosan rossz
> címkéket gyártana.** Ez a projekt visszatérő mintája: a veszélyes hibák nem
> elszállnak, hanem működnek.

---

## 3. (Q1) Az időbélyeg-kérdés

### 3.1 Három különböző időpont

Rendszeresen összekeverik őket, pedig más-más dolgot jelentenek:

| Mező | Mit jelent | Használható-e `t0`-nak |
|---|---|---|
| `filingDate` | A beadvány **hivatalos dátuma** — csak nap, óra nélkül | **Nem** |
| `acceptanceDateTime` | Amikor az EDGAR ténylegesen befogadta és közzétette | Általában igen |
| A sajtóközlemény ideje | Amikor az információ tényleg kikerült a hírügynökségi drótra | Ez lenne az igazi |

### 3.2 A `filingDate` miért csapda

Az EDGAR szabálya: ha a beküldés **17:30 ET előtt** indul, a beadvány aznapi
`filingDate`-et kap. Ha utána, akkor a következő munkanap 6:00 ET dátumát kapja,
és **csak másnap kerül közzétételre**.

Vagyis a `filingDate` egy **adminisztratív címke, nem egy időpont**: egy 17:29-kor
és egy 09:15-kor beadott dokumentum ugyanazt a `filingDate`-et kapja, pedig
nyolc órányi kereskedés választja el őket. Napi felbontáson ez fél nap csúszás,
órás felbontáson végzetes.

*(Kivétel: a 3-as, 4-es és 5-ös űrlapok — a bennfentes ügyletek — mentesülnek a
17:30-as határ alól, és 22:00-ig még aznap közzétehetők. Ezért van a Form 4-nek
szokatlanul tiszta időbélyege.)*

### 3.3 A rés, ami a 2.02-es 8-K-t érinti

Az `acceptanceDateTime` azt mondja meg, mikor lett nyilvános **a beadvány** —
nem azt, mikor lett nyilvános **az információ**. Egy gyorsjelentésnél a sorrend
jellemzően ez:

```
16:05  a sajtóközlemény kimegy a drótra   ← itt reagál a piac
16:47  a 8-K beérkezik az EDGAR-ra        ← ezt látjuk mi
```

Ha a 16:47-et vesszük `t0`-nak, akkor a hatás egy része **az eseményünk előtt**
történik. A címkéző ezt úgy látja, hogy a `CAR` már a nulladik pillanatban kint
van a zajsávon — azaz **nulla késleltetés**. Az egész eloszlásunk a gyors vég felé
tolódik, és semmilyen hibaüzenet nem jelzi.

A lehetséges javítás — az EX-99.1 mellékletbe ágyazott sajtóközlemény saját
időbélyegének kiparse-olása — nyitott kérdés maradt. Az architektúrát nem
befolyásolja, ezért halasztottuk.

### 3.4 A tágabb elv: mikortól *ismert* egy adat

Ugyanez a kérdés visszatér a jellemzőknél (Phase 3), és ott egy általánosabb
formában érdemes kimondani:

> **Egy adat időbélyege nem az az időpont, amikortól az adat ismert volt.**

Egy 2024-03-06-ra bélyegzett *napi* gyertya az egész kereskedési napot lefedi,
és csak a 16:00-s záráskor lesz teljes. Egy 10:30-ra bélyegzett *órás* gyertya
11:30-ig tart. Ha a nyers bélyeget hasonlítod a `t0`-hoz, akkor beengeded
pontosan azt a gyertyát, amiben a reakció benne van.

Ezért a [pit.py](src/event_latency/features/pit.py) `before()` függvénye nem a
bélyeget, hanem a **befejeződést** hasonlítja a `t0`-hoz (`known_after` eltolással:
napi adatnál záróidő, órásnál egy óra).

**Mit ér ez a gyakorlatban?** PENN, 2023-11-02 07:00-s (nyitás előtti) esemény,
20 napos realizált volatilitás:

| | érték |
|---|---|
| naiv szeletelés | 0,0458 |
| őrzött (`before`) | **0,0330** |

A naiv változat **39%-kal felfújta** a volatilitást, mert behúzta az eseménynap
saját gyertyáját. És mivel a realizált volatilitás korrelál a hatás nagyságával,
ez a szivárgás **prediktívnek láttatta volna a modellt**. A 16:18-as (zárás utáni)
eseménynél a két szám azonos — ott a nap tényleg lezárult, az információ
jogosan ismert.

> **A szivárgás soha nem hibaüzenetként jelenik meg, hanem gyanúsan jó
> eredményként.** Ezért épült a védőkorlát az első jellemző előtt, nem utána.

---

## 4. (Q3) Mi számít „a hatásnak"

Két jelölt volt: a horizont végi `CAR_H`, vagy a csúcs $|CAR|$.

### 4.1 Miért rossz becslendő mennyiség a csúcs

Ez tiszta matematika, nem ízlés kérdése. Egy **zaj-bolyongás maximuma a
konstrukciójából adódóan felfelé torzított**: akkor is pozitív, ha a valódi hatás
pontosan nulla.

Szemléletesen: dobj fel egy érmét 20-szor, és lépj +1-et vagy −1-et. A végén
átlagosan 0-ban leszel. De a **legmesszebb**, ahová közben eljutottál, garantáltan
nem 0 — a maximum mindig legalább akkora, mint a végpont. Sodródás nélküli Brown-mozgásra
a várható maximum zárt alakban is felírható:

$$\mathbb{E}\left[\max_{s \le H} W_s\right] = \sigma\sqrt{\frac{2H}{\pi}} \approx 0{,}798\,\sigma\sqrt{H}$$

Vagyis a csúcs $|CAR|$ **elsősorban azt méri, meddig néztük, nem azt, mennyi történt.**
Ha a horizontot megduplázod, a „hatás" magától $\sqrt{2}$-szeresére nő, anélkül hogy
a világban bármi változott volna. Ez nem mérőszám.

### 4.2 Miért a terminális `CAR_H` a helyes választás

Kettős okból: egyrészt **torzítatlan** (nulla valódi hatásnál a várható értéke nulla),
másrészt az egész PEAD-irodalom pontosan ezt méri — így a mi számaink
összevethetők az övékkel.

### 4.3 A simítás miért nem kozmetika

A `CAR_H` egyetlen zajos húzás. Ha az utolsó nap véletlenül nagyot ugrik, az az
egész eseményre elviszi a hatásbecslést.

Ha `CAR_H` helyett az ablak **utolsó 5 napjának átlagát** vesszük, akkor az
[1.3-as varianciaszabály](#13-a-véletlen-bolyongás-és-a-gyök-szabály) fordítva
működik: $n$ nagyjából független megfigyelés átlagának szórása
$\sigma/\sqrt{n}$, tehát a célváltozó szórása körülbelül $\sqrt{5} = 2{,}24$-szeresen
csökken, miközben a jelentése lényegében ugyanaz marad.

Egy szinte ingyenes lépés, ami egy önkényes konstans (az „utolsó nap") törékenységét
megszünteti.

---

## 5. (Q4) Mi a „késleltetés" — és miért nem az eredeti definíció

Az eredeti terv szerint: az első $\tau$, ahol $|CAR(0,\tau)| \ge p \cdot |CAR_H|$,
$p = 0{,}5$-tel. Magyarul: „mikor teljesült a végső hatás fele". Ezzel két,
egymástól független baj van, és a második súlyos.

### 5.1 Ez a definíció soha nem tud cenzorálni

$\tau = H$-nál triviálisan igaz, hogy $|CAR(0,H)| = |CAR_H| \ge 0{,}5 \cdot |CAR_H|$.
Tehát az átlépés **mindig megtörténik** a horizonton belül. A jobbról cenzorált
halmaz üres.

A teljes túléléselemzési gépezet — a Cox-modell, az AFT, a cenzorált likelihood —
így fölöslegessé válik, mert nincs mit cenzorálni. És ami még rosszabb: elveszne
a „nem volt hatás" kategória, ami pedig az események **90%-a**.

### 5.2 A tiszta zaj $H/2$ körüli késleltetést kap — a Brown-híd

Ez a súlyosabb baj, és érdemes végigvezetni, mert egyszerűbb, mint amilyennek látszik.

Vegyünk egy eseményt, aminek **nulla a valódi hatása**: a `CAR` egy sodródás nélküli
bolyongás. A zajsáv-szűrő viszont csak azokat tartja meg, ahol a `CAR_H` nagy —
azaz ahol a zaj *véletlenül felhalmozódott*.

**A levezetés, sztochasztikus analízis nélkül.** Tegyük fel, hogy 20 napi lépés
összege $a$. Hír nincs, tehát a lépések **felcserélhetők**: semmi okunk azt hinni,
hogy a 3. nap többet adott hozzá, mint a 17. Ha a teljes összegről annyit tudunk,
hogy $a$, akkor **minden egyes nap várható hozzájárulása $a/20$**. Tehát a
$t$-edik napig felhalmozott várható érték:

$$\mathbb{E}[CAR(t) \mid CAR_H = a] = \frac{t}{H} \, a$$

Ez egy **egyenes** a nulláról az $a$-ba. (Ezt hívják **Brown-hídnak**: egy
bolyongás, aminek a két végpontja rögzített.) Az $a/2$ szintet ez az egyenes
pontosan az ablak felénél metszi:

> **A valódi, nagy események gyorsan lezajlanak. A tiszta zaj-események, amik
> átcsúsznak a szűrőn, közepes késleltetés címkét kapnak.**

Egy modell tehát szépen teljesíthet úgy, hogy közben semmi mást nem tanul meg,
mint azt, hogy *„mekkora a valódi jel a zajhoz képest"* — ez egy **magnitúdó-modell,
késleltetés-jelmezben**. Pontosan az a fajta eredmény, ami jól néz ki és semmit nem ér.

**És ez nem elméleti aggodalom maradt.** A placebo-mérés pontosan ezt mutatta
($k = 3{,}34$, $H = 20$, hol lépnek ki a kilépő útvonalak):

| kilépések megoszlása | 0. nap | 1–2 | 3–5 | 6–10 | 11–20 | átlag |
|---|---|---|---|---|---|---|
| valódi események | **79,8%** | 11,4% | 3,9% | 1,8% | 3,1% | 0,9 |
| placebo (tiszta zaj) | 27,4% | 19,4% | 11,3% | 16,1% | **25,8%** | 5,4 |

A zaj szétterül az ablakon, sőt a vége felé torlódik. A valódi hatás a 0. napra esik.
A Phase 0-ban leírt jóslat betű szerint teljesült.

### 5.3 A megoldás: abszolút sáv

$$\tau_i = \min\{\tau : |CAR_i(0,\tau)| \ge k \cdot \sigma_i(\tau)\}$$

ahol $\sigma_i(\tau)$ a részvény **saját** esemény előtti szórásából számolt zajsáv.
Három dolgot nyerünk vele:

1. **A cenzorálás valódi lesz.** Ami nem lép ki a sávból $H$-ig, az őszintén
   jobbról cenzorált — és ez egyben a „nem volt hatás" osztály.
2. **Eltűnik a Brown-híd-műtermék**, mert a küszöb már nem függ attól a végponttól,
   amire szűrtünk.
3. **A $k$ kalibrálható, nem feltételezett.** Lásd a következő szakaszt.

Figyeld meg, hogy $\sigma_i(\tau)$ nagyjából $\sqrt{\tau}$ szerint nő, tehát a sáv
**kiszélesedik** — és ez helyes, mert [a zaj is így halmozódik](#13-a-véletlen-bolyongás-és-a-gyök-szabály).

**Egy hasznos átírás.** Ha a CAR-t elosztjuk a sávval, megkapjuk a *normalizált
útvonalat*:

$$z_n = \frac{|CAR(0,n)|}{\sigma_i(1)\sqrt{n}}$$

azaz „hány sávszélességnyire vagyunk". Ekkor a $k$ szinten való kilépés egyszerűen
annyi, hogy $z_n \ge k$, és **a legkisebb $k$, amin egy útvonal valaha kilép,
pontosan $\max(z)$.** Egyetlen végigfutás az útvonalon tehát az összes $k$-ra
egyszerre megválaszolja a kérdést — ettől lesz olcsó a kalibráció.
([latency.py](src/event_latency/labels/latency.py), `normalised_path`.)

**Egy elvetett bonyolítás, mérés alapján.** Kézenfekvő lenne $\sigma_i(\tau)$-t
közvetlenül mérni átfedő ablakokból, ahelyett hogy $\sigma_i(1)\sqrt{\tau}$-t
feltételeznénk (a valódi skálázás ~0,88, nem 1,00, a vételi-eladási ár pattogása
miatt — Roll 1984). Megépült, és a stabilitási teszt megölte:

| | split-half log-korreláció | tipikus elmozdulás |
|---|---|---|
| $\sigma_i(1)$, napi szórás | **0,790** | 24% |
| $\rho_i$, a skálázási arány | **0,089** | 29% |

A napi szórás perzisztens, érdemes részvényenként becsülni. A skálázási arány
viszont **zaj**: 220 napból csak ~11 független 20 napos ablak van, abból nem lehet
megbecsülni. Így $\rho$ egy közös konstans — és **egy közös konstans, ami az egész
sávot szorozza, pontosan az, ami a kalibrált $k$ már úgyis.**

### 5.4 A `k` kalibrálása placebo ablakokon

Nem feltételezzük, hanem **megmérjük** a küszöböt. A recept:

1. Keress olyan időablakokat, ahol a cég **nem adott be semmit** (±H-t blokkolva
   minden 8-K körül) — ezek a **placebo ablakok**.
2. Futtasd le rajtuk **pontosan ugyanazt a címkézőt**, mindegyiket a saját
   point-in-time piaci modelljével és $\sigma_i(1)$-jével.
3. Nézd meg, milyen arányban „lépnek ki" — ez a **hamis riasztási ráta**.
4. Válaszd azt a $k$-t, ahol ez a ráta a célértéket adja (nálunk 5%).

**Miért valódi placebo ablak, és nem szintetikus zaj?** Mert egy IID újramintavételezés
szétverné a soros korrelációt, és pont visszaadná a $\sqrt{\tau}$ skálázást, amiről
tudjuk, hogy ~12%-kal téves. A valódi ablakokban az autokorreláció, a vastag farok
és a volatilitásklaszterezés **pontosan úgy van benne, ahogy a valóságban** — mert
az a valóság.

*(Egy őszinte fenntartás: egy véletlen ablak is tartalmazhat katalogizálatlan hírt,
tehát a hamis riasztási ráta valójában felső becslés a tiszta zajra. Ez a biztonságos
irány: inkább szigorúbb küszöböt kapunk, mint lazábbat.)*

**Az eredmény, és miért volt erre szükség.** 885 valódi esemény, 1223 placebo ablak:

| k | placebo kilépés | valódi kilépés | többlet |
|---|---|---|---|
| 1,5 | 35,8% | 67,6% | +31,8pp |
| 2,0 | **17,6%** | 50,8% | +33,3pp |
| 2,5 | 10,2% | 39,1% | +28,9pp |
| 3,0 | 6,5% | 30,5% | +24,0pp |
| **3,34** | **5,0%** | **25,8%** | +20,8pp |

A SPEC eredeti helyőrzője $k = 2$ volt. Az **17,6%-os hamis riasztási rátát**
jelentett volna az 5% helyett — vagyis minden hatodik „esemény" kitalált.

> **És itt a tanulság, ami általánosítható.** Az [1.2-ben](#12-szórás-eloszlás-z-érték)
> kiszámoltuk, hogy $k = 2$ *pontonként* 4,6%-os valószínűségű. A mért, *útvonalra*
> vett ráta 17,6% — majdnem négyszerese. $k = 3$-nál a pontonkénti 0,27% mellett
> a mért 6,5% áll, ami **24-szeres**. Ez az **első átlépés (first-passage) problémája**:
> ha 20 napon át *bármikor* kiléphetsz, akkor 20 esélyed van rá, nem egy.
> Aki egy útvonalra pontonkénti küszöböt használ, az szisztematikusan túl sok
> hamis pozitívot fog termelni — és soha nem fogja észrevenni.

### 5.5 Precizitás: mire elég egy 5%-os hamis riasztási ráta?

Ez az a szám, ami a projekt sorsát eldöntötte. Ha a valódi események $R$ arányban
lépnek ki, és a placebo $F$ arányban, akkor a „detektálás" mennyire megbízható?

$$\text{precizitás} \approx \frac{R - F}{R}$$

Az indoklás: 100 kilépésből $F$ az, amennyi hír nélkül is kilépne, tehát $R - F$
a valódi hatásnak tulajdonítható **többlet**.

| minta | $R$ | $F$ | precizitás |
|---|---|---|---|
| in-session (piac nyitva `t0`-kor) | ~11,3% | 5,0% | **~56%** |
| kereskedési időn kívül | 18,8% | 5,0% | ~73% |

**Az in-session detektálások nagyjából fele hamis pozitív.** És ezek a hamis
pozitívok nem semlegesek: az [5.2 szerint](#52-a-tiszta-zaj-h2-körüli-késleltetést-kap--a-brown-híd)
a placebo kilépések későre esnek, tehát a szennyeződés **felfelé torzítja a mért
késleltetés-eloszlást**. Erre válasz a [8. fejezet](#8-zaj-és-jel-szétválasztása-dekonvolúció).

### 5.6 Miért csak diagnosztika a csúcsig eltelt idő

Sodródás nélküli bolyongásnál a maximum **helye** arcus-szinusz eloszlású
(Lévy harmadik arcus-szinusz törvénye), sűrűségfüggvénye a $[0,1]$-re normált időben:

$$f(t) = \frac{1}{\pi\sqrt{t(1-t)}}$$

Ez **U-alakú**: a tömeg a két végponton torlódik. Meglepő, de igaz — egy tiszta
bolyongás maximuma legvalószínűbben rögtön az elején vagy rögtön a végén van,
a legkevésbé valószínűen középen.

Rossz címke — de **kiváló teszt**: ha a csúcsidő-eloszlásod arcus-szinusznak néz ki,
akkor az eseményeid zajból állnak. Ingyenes null-detektor.

---

## 6. (Q6) Miért 20 kereskedési nap

Egyetlen feszültség dönti el, és ezt már ismered az [1.3-ból](#13-a-véletlen-bolyongás-és-a-gyök-szabály):
**a zaj $\sqrt{H}$ szerint halmozódik, a valódi hatás nem.**

| H | zajszint $\sigma\sqrt{H}$ ($\sigma = 2\%$) |
|---|---|
| 5 nap | ~4,5% |
| 20 nap | ~8,9% |
| 60 nap | ~15,5% |

Egy tipikus 8-K néhány százalékot mozdít. $H = 60$-nál — a klasszikus PEAD-ablaknál —
a zajpadló már **nagyobb, mint maga a jel**: az ablakot háromszorozod, a jel-zaj
arányt rontod.

**Ezt is megmértük, nem csak levezettük.** Az események hányad része lépi túl a
zajpadlót:

| H | ≥1 szórás | ≥2 szórás | ≥3 szórás |
|---|---|---|---|
| 5 | 48,9% | **22,3%** | 9,5% |
| 20 | 36,9% | **11,8%** | 2,8% |
| 60 | 35,8% | 8,9% | 2,4% |

$H = 60$ **szigorúan rosszabb** $H = 20$-nál: hosszabb ablak, ugyanannyi jel.

$H = 20$ mellett szól még, hogy egy cég ritkán ad be két lényeges anyagot egy
hónapon belül, tehát a szennyeződési kockázat (hogy egy másik hír keveredik bele)
is alacsonyabb.

**Amit cserébe elveszítünk:** a *Lazy Prices* típusú hatások **havi** horizonton
élnek, azokat egy 20 napos ablak nem látja. Ezt dokumentált korlátként fogadjuk el,
nem nyújtjuk meg érte a horizontot.

> **A központi feszültség, kimondva.** Rövid $H$: sok eseményt detektálsz, de a
> késleltetésnek alig van helye változni (H=5-nél napi felbontáson hat lehetséges
> érték van, és a fele már a 0. napon megoldódik). Hosszú $H$: van tere a
> késleltetésnek, de csak az események ~12%-ánál van egyáltalán detektálható jel.
> **Ez a feszültség az, aminek a feloldására az intraday adat létezik.**

---

## 7. (Q5/Q7) Cenzorálás és túléléselemzés

Ez a fejezet a projekt fogalmi közepe. Ha a többit átugrottad, ezt ne.

### 7.1 Mi a cenzorálás

**Jobbról cenzorált** megfigyelés az, ahol tudjuk, hogy az esemény *még nem
következett be* $H$-ig, de azt nem, hogy mikor fog.

Hétköznapi analógia: egy gyógyszer-vizsgálatban 5 évig követsz betegeket.
Aki a 3. évben meggyógyul, arról pontos adatod van. Akiről az 5. év végén annyit
tudsz, hogy még él — az nem hiányzó adat, és **nem az, hogy pont az 5. évben halt meg.**
Annyit tudsz róla: „legalább 5 évig élt". Ez az információ, és pontosan ennyi.

Nálunk: egy esemény, ami $H$-ig nem lépett ki a sávból, azt mondja, hogy
**„a késleltetése legalább $H$"**. Ez egyszerre a cenzorált osztály és a
„nem volt hatás" osztály — ugyanaz a megfigyelés két néven.

### 7.2 Két rossz megoldás, mindkettő némán hamis

| rossz kezelés | mi történik |
|---|---|
| **kidobod a cenzoráltakat** | Rendszeresen a *lassúakat* távolítod el → a becsült késleltetés **lefelé torzul** |
| **$H$-nak veszed őket** | Azt állítod, pont a horizonton következtek be → **mesterséges torlódás** a végponton |

Egyik sem dob hibát. Mindkettő egy szépen kinéző, hamis eloszlást ad.

**És hogy ez mekkora torzítás a mi adatunkon, számmal:**

| | |
|---|---|
| a *megfigyelt* időtartamok naiv mediánja | **1 bar** |
| Kaplan–Meier medián | **NEM LÉTEZIK** |
| $S(H)$, a soha meg nem oldódók aránya | **90,6%** |

A naiv medián nem „pontatlanabb becslése ugyanannak" — **más kérdésre válaszol.**
Azt mondja meg, hogy a megoldódó 9,4% milyen gyorsan oldódik meg, és azok
pont a gyorsak. A populációról semmit nem mond.

### 7.3 Túlélésfüggvény és hazard

Két függvény, és minden más ebből a kettőből következik.

**Túlélésfüggvény** $S(t)$ — annak a valószínűsége, hogy $t$-ig *még nem*
következett be az esemény:

$$S(t) = P(T > t)$$

$S(0) = 1$-ről indul, monoton csökken. A mi adatunkon $S(35) = 0{,}906$.

**Hazard** (kockázati függvény) $h(t)$ — annak a valószínűsége, hogy *most*
következik be, **feltéve hogy eddig még nem**:

$$h(t) = P(T = t \mid T \ge t)$$

Ez a kulcs fogalom, és a feltételesség a lényege. Nem azt kérdezi, „mennyi eséllyel
oldódik meg a 3. barban" (arra sok esemény már rég megoldódott volna), hanem azt:
**„aki eddig kibírta, annak mennyi az esélye, hogy pont most történik meg vele".**

A kettő kapcsolata a szorzatszabály — életben maradni $t$-ig annyi, mint minden
egyes lépésnél nem meghalni:

$$S(t) = \prod_{s \le t} \bigl(1 - h(s)\bigr)$$

### 7.4 Kaplan–Meier — kézzel kiszámolva

A Kaplan–Meier az az becslő, ami a cenzorált megfigyeléseket **felhasználja** ahelyett,
hogy eldobná. Minden olyan időpontban, ahol történt esemény, beszoroz egy feltételes
túlélési tényezővel:

$$\hat S(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right)$$

ahol $d_j$ az adott időpontban bekövetkezett események száma, $n_j$ pedig a
**kockázatnak kitettek** száma — akik addig még nem oldódtak meg és még nem
estek ki.

**Kis példa, 10 megfigyeléssel:**

| idő | kockázatban ($n$) | esemény ($d$) | cenzorált | $1 - d/n$ | $S(t)$ |
|---|---|---|---|---|---|
| 0 | 10 | 1 | 0 | 0,900 | 0,900 |
| 1 | 9 | 0 | 2 | 1,000 | 0,900 |
| 2 | 7 | 1 | 0 | 0,857 | **0,771** |

Figyeld meg az 1. sort: a két cenzorált megfigyelés **nem csökkenti $S$-t** (nem
történt velük esemény), de **kiesnek a nevezőből**. Ezért lesz a 2. időpontban
7 a kockázatnak kitettek száma, nem 9. Ez az egész trükk: „eddig kibírta"
beleszámít, „utána mi lett vele" nem.

**A mi adatunkon** a cenzorálás mind a horizonton történik (adminisztratív
cenzorálás), tehát a képlet leegyszerűsödik az empirikus görbére:

$$S(H) = 1 - \frac{319}{3396} = 1 - 0{,}0939 = \mathbf{0{,}906}$$

A tényleges görbe: $S(0) = 0{,}966$, $S(1) = 0{,}952$, $S(2) = 0{,}946$,
$S(6) = 0{,}930$, $S(13) = 0{,}917$, $S(35) = 0{,}906$.

Az első lépcső a legnagyobb: $1 - 0{,}966 = 3{,}4\%$, azaz ~115 esemény,
a 319 megfigyelt megoldódás **36%-a** már a 0. barban lezajlik.

**És itt a medián kérdése.** A medián az a $t$, ahol $S(t) = 0{,}5$. Ez a görbe
**soha nem éri el az 0,5-öt** — 0,906-nál beáll. Tehát a medián nem nagy szám,
hanem **nem létezik**. A [baselines.py](src/event_latency/models/baselines.py)
`km_median` ilyenkor `None`-t ad vissza, nem extrapolál.

> **Ez nem az elemzés hiányossága, hanem a cenzorálás üzenete arról, hogy mit
> nem bír el az adat.**

### 7.5 A likelihood: hogyan mondja el egy cenzorált megfigyelés, amit tud

A helyes kezelés a likelihoodban van. Egy **megfigyelt** eseményre a sűrűséget
használjuk, egy **cenzorált** eseményre viszont csak annyit tudunk, hogy $T > H$ —
tehát a túlélésfüggvényt:

$$\mathcal{L} = \prod_{i} \underbrace{f(t_i)^{\delta_i}}_{\text{megfigyelt}} \cdot \underbrace{S(t_i)^{1-\delta_i}}_{\text{cenzorált}}$$

ahol $\delta_i = 1$ ha megfigyelt, 0 ha cenzorált. (A kitevős írásmód csak trükk:
minden megfigyelésnél a két tényező közül az egyik 1-re egyszerűsödik.)

> **Ez az egész projekt fogalmi közepe egyetlen képletben:** a cenzorált megfigyelés
> nem vész el, csak kevesebbet mond — „legalább eddig tartott" —, és pontosan
> ennyivel járul hozzá.

### 7.6 Diszkrét idejű hazard = közönséges logisztikus regresszió

Ez a projekt legelegánsabb trükkje, és nem kell hozzá új gépezet.

**A recept.** Bontsd szét minden eseményt **annyi sorra, ahány intervallumot
túlélt**. Minden sor célváltozója bináris: „megoldódott-e *ebben* az
intervallumban, feltéve hogy addig még nem". Erre illessz egy logisztikus
regressziót. **A kapott illesztett valószínűség pontosan a diszkrét hazard
$h(t \mid x)$.** ([hazard.py](src/event_latency/models/hazard.py), `to_person_period`.)

**Kiszámolva, két eseményre.** Egy esemény, ami a 2. barban oldódott meg:

| sor | `t` | `y` |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 1 | 0 |
| 3 | 2 | **1** |

A Bernoulli-likelihoodja: $(1-h_0)(1-h_1) \, h_2$ — pont a „kibírta a 0-t,
kibírta az 1-et, megtörtént a 2-ben" valószínűség.

Egy esemény, ami $H = 35$-ig cenzorálódott: **36 sort ad, mindegyik $y = 0$.**
Soha nem kap $y = 1$ sort, mert soha nem oldódott meg. A likelihoodja:

$$\prod_{t \le H} (1 - h_t) = S(H)$$

> **Ez a trükk lényege: a cenzorált tag a túlélésfüggvény, és ingyen kiesik
> egy közönséges logisztikus regresszióból.** Semmit nem imputálunk, semmit
> nem dobunk el.

**Két dolog, ami megharap, ha nem figyelsz rá:**

*Nem pszeudo-replikáció.* 3396 esemény ~112 000 sorrá bomlik, miközben csak 319
megoldódás van. Ez elsőre csalásnak tűnik („felfújtam a mintát"), de nem az:
a likelihood **pontosan faktorizálódik** (lásd fent), tehát a sorok a túlélésre
feltételesen függetlenek, és a naiv standard hibák helyesek. Amit viszont
*tényleg* elront: a **meg nem figyelt eseményszintű heterogenitás** (frailty) —
ha az események olyan okból különböznek, amit a jellemzők nem fognak meg,
akkor a reziduumok eseményen belül korrelálnak, és a naiv hibák túl szűkek.
~90%-os gyógyult hányad mellett ez szinte biztos, ezért a hibák eseményenként
klaszterezve vannak. Szintetikus adaton mérve: ~7%-kal szélesebb hibák, amikor
tényleg van rejtett heterogenitás, és ~0%, amikor a modell helyes.

*Az alap-hazard nem lapos.* A 0. bar a legtöbb eseménynél a nyitási rést hordozza,
és semmiben nem hasonlít a 20. barra. Ezért a hazard nem egyetlen meredekséggel,
hanem **vödrökkel** van modellezve, pontosan a dekonvolúció binjeivel egyezően
(bar 0 / 1–2 / 3–6 / 7–13 / 14+) — így az öt paraméter közvetlenül összevethető
a [8. fejezet](#8-zaj-és-jel-szétválasztása-dekonvolúció) visszanyert
jeleloszlásával.

### 7.7 Gyógyult hányad (cure fraction)

A standard túléléselemzés hallgatólagosan feltételezi, hogy **mindenkivel
előbb-utóbb megtörténik** az esemény — csak nem láttuk meg a horizonton belül.

Némelyik beadványban viszont tényleg nincs hír. Azoknál **soha nem lesz hatás**,
nem csak később. Ezt hívják **gyógyult hányadnak**.

Az empirikus teszt egyszerű: illessz Kaplan–Meier görbét.

* Ha $S(H)$ **nullához tart** → sima cenzorálás, minden rendben.
* Ha jóval nulla fölött **platóra áll be** → valódi gyógyult hányad van.

**A kapu eldőlt, és nem félig.** A mi görbénk **0,906-nál áll be** és soha nem
közelíti az 0,5-öt. Egy ~90%-os gyógyult hányad mellett a **mixture-cure**
komponens nem opció, hanem kötelező: minden eseménynek van egy $p$ valószínűsége,
hogy egyáltalán „gyógyítható" (van benne valódi hatás), és csak ezen belül van
értelme késleltetésről beszélni.

Ezt a döntést **bizonyíték hozta meg, nem érvelés** — pontosan így volt előre
kimondva a Phase 0-ban.

### 7.8 Hogyan mérjük, jó-e a modell

**C-index (Harrell-féle konkordancia).** Egyetlen kérdés: ha veszek két eseményt,
amikről tudom, melyik oldódott meg előbb, a modell **helyes sorrendbe rakja-e** őket?

$$C = \frac{\text{helyesen rangsorolt párok}}{\text{összehasonlítható párok}}$$

* $C = 0{,}5$ — érmedobás, a modell semmit nem rangsorol.
* $C = 1{,}0$ — tökéletes rangsor.

Cenzorálás mellett nem minden pár összehasonlítható: ha A a 2. barban megoldódott
és B a 35.-ben cenzorálódott, akkor tudjuk, hogy A volt a gyorsabb (a pár
használható). De ha **mindkettő cenzorálódott**, semmit nem tudunk a sorrendjükről
(a pár kiesik).

A mért alapmodellek:

| alapmodell | C-index | konstans fölött |
|---|---|---|
| konstans | 0,5000 | — |
| 8-K item szerint | **0,6385** | +0,1385 |
| likviditási decilis szerint | 0,5532 | +0,0532 |

**A figyelmeztetés, ami ehhez tartozik.** 90,6%-os cenzorálás mellett egy
csoportonkénti kilépési rátából épített kockázati pontszám főként azt rangsorolja,
hogy **egyáltalán detektálunk-e hatást**, nem azt, hogy **mikor**. A 0,6385
valódi jel, de nagyrészt *detektálási* jel. A kettő szétválasztása pontosan az,
amire a mixture-cure modell való — addig ezek a számok **detektálási alapmodellként**
olvasandók.

**Restricted mean survival time.** Mivel a legtöbb egyedi görbe soha nem metszi
a 0,5-öt, az előrejelzett *medián* sem létezik. Helyette a görbe alatti területet
használjuk, $\sum_t S(t)$ — ez mindig létezik, és a „várható túlélési idő a
horizonton belül" értelmezése van. A kockázati pontszám ennek a negáltja:
magasabb = előbb oldódik meg.

---

## 8. Zaj és jel szétválasztása: dekonvolúció

Az [5.5-ben](#55-precizitás-mire-elég-egy-5-os-hamis-riasztási-ráta) kiderült,
hogy az in-session detektálások fele hamis. Két út volt:

1. **Emeld a `k`-t.** Mintaméretet cserélsz precizitásra.
2. **Dekonvolválj.** A null-eloszlás **ismert** — placebo ablakokból mértük —,
   tehát ki lehet vonni, nem csak együtt élni vele.

A második az őszintébb, és a már elvégzett munkát használja.

### 8.1 A keverékmodell

A megfigyelt kilépésiidő-eloszlás két komponens keveréke:

$$\text{megfigyelt}(t) = p \cdot \text{jel}(t) + (1-p) \cdot \text{null}(t)$$

* **null$(t)$** — mérve, placebo ablakokból. Nem feltételezve.
* **$p$** — a többlet-kilépési rátából azonosítva:

$$p = \frac{R - F}{R}$$

ahol $R$ a valódi események kilépési rátája, $F$ a kalibrált hamis riasztási ráta.
Az indoklás: 100-ból $R$ lép ki, ebből $F$ az, ami hatás nélkül is kilépne, tehát
$R - F$ a valódi hatásnak tulajdonítható többlet.

**Figyeld meg:** ez pontosan ugyanaz a képlet, mint az [5.5 precizitása](#55-precizitás-mire-elég-egy-5-os-hamis-riasztási-ráta).
A $p$ *az* a precizitás. Nem véletlen: ugyanazt a kérdést teszi fel.

Számmal: $R = 11{,}3\%$, $F = 5{,}0\%$ →

$$p = \frac{0{,}113 - 0{,}050}{0{,}113} = \mathbf{0{,}558}$$

*(Ez konzervatív: minden null-ráta szerinti kilépést a null komponensnek
tulajdonít, beleértve azokat is, amik történetesen valódi hatású eseményeken
ülnek. Tehát **alábecsli** $p$-t, azaz a korrekció legfeljebb túl kicsi.)*

### 8.2 A dekonvolúció, binről binre kiszámolva

Átrendezve a keverékképletet:

$$\text{jel}(t) = \frac{\text{megfigyelt}(t) - (1-p)\cdot\text{null}(t)}{p}$$

$p = 0{,}558$, tehát $1 - p = 0{,}442$. Számoljuk ki mind az öt bint:

| bin | megfigyelt | null | számolás | **jel** |
|---|---|---|---|---|
| bar 0 | 40,3% | 19,0% | $(0{,}403 - 0{,}442 \times 0{,}190)/0{,}558$ | **57,0%** |
| bar 1–2 | 20,1% | 18,4% | $(0{,}201 - 0{,}442 \times 0{,}184)/0{,}558$ | **21,5%** |
| bar 3–6 | 14,9% | 16,9% | $(0{,}149 - 0{,}442 \times 0{,}169)/0{,}558$ | **13,3%** |
| bar 7–13 | 13,0% | 19,0% | $(0{,}130 - 0{,}442 \times 0{,}190)/0{,}558$ | **8,2%** |
| bar 14+ | 11,7% | 26,6% | $(0{,}117 - 0{,}442 \times 0{,}266)/0{,}558$ | **0,0%** |

Az utolsó sor érdekes: $0{,}442 \times 0{,}266 = 0{,}1176$, ami **nagyobb**, mint
a megfigyelt 0,117. A számláló −0,0006, elosztva $p$-vel **−0,001**.

Ez a **levágott negatív tömeg**, és a kód külön visszaadja
([deconvolve.py](src/event_latency/labels/deconvolve.py)), mert ez a keverékmodell
illeszkedési diagnosztikája. **0,001 gyakorlatilag nulla:**

> A megfigyelt eloszlás **tényleg** $p \cdot \text{jel} + (1-p) \cdot \text{null}$
> alakú. Ez itt mért tény, nem az adatra ráerőltetett feltevés. Ha a modell rossz
> lenne, nagy negatív tömeget kapnánk.

### 8.3 Mit mond az eredmény

Három dolgot, és mindhárom fontos:

**1. A korrekció előre mozgatta a tömeget, ahogy jósoltuk.** A bar 0 a megfigyelt
40,3%-ról 57,0%-ra nő. A szennyeződés **tényleg felfelé torzította** a mért
késleltetést — pontosan abban az irányban, amit a
[Brown-híd érv](#52-a-tiszta-zaj-h2-körüli-késleltetést-kap--a-brown-híd) megjósolt.

**2. A lassú farok teljes egészében zaj volt.** Bar 14+: megfigyelt 11,7%,
null 26,6%, jel **0,0%** (90%-os CI: [0%, 8,2%]). Lényegében **egyetlen valóban
érintett in-session esemény sem tart tovább ~13 barnál** (két kereskedési napnál).
Minden „lassúnak" látszó esemény placebo-szerű útvonal volt.

**3. De a késleltetés valódi.** A jeltömeg **43%-a az első bar után** van:
21,5% a bar 1–2-ben, 13,3% a 3–6-ban, 8,2% a 7–13-ban. A bar 0-ra vonatkozó
90%-os konfidenciaintervallum **[44,7%, 67,4%]**, ami **határozottan kizárja
a 100%-os azonnali abszorpció nullhipotézisét.**

> **Ez a projekt válasza.** Az in-session hatás nagyjából **57%-a** az első órán
> belül érkezik, **43%-a később** — és lényegében az egész két kereskedési napon
> belül lezajlik.

**És a korlát, ami ebből következik.** A dekonvolúció az **aggregált** eloszlást
javítja ki. Arról nem mond semmit, hogy **melyik konkrét esemény** jel és melyik
zaj. Egy nyers címkékre illesztett túlélésmodell tehát továbbra is szennyezett
célváltozót tanulna — **ezért kell mixture-cure modell**, amelyik minden eseményhez
külön hordoz egy „valódi hatás" valószínűséget.

---

## 9. Miért az in-session minta a válasz

Ez a projekt legfontosabb empirikus felfedezése, és teljes egészében elméleti
okokból következik — csak épp senki nem gondolta végig előre.

### 9.1 A megfigyelés

Ugyanazon a mintán, `t0` szerint kettébontva ($H = 35$ bar, $k = 3{,}46$):

| | n | kilépési ráta | bar 0 | bar 1–6 | később | medián |
|---|---|---|---|---|---|---|
| **`t0` kereskedési időben** | 86 | 11,6% | **40,0%** | **60,0%** | 0,0% | **2 bar** |
| `t0` kereskedési időn kívül | 179 | 27,4% | **75,5%** | 18,4% | 6,1% | 0 |
| placebo | 618 | 5,0% | 22,6% | 45,2% | 32,3% | 5 |

### 9.2 A magyarázat

Órás felbontásra váltani önmagában **semmit nem változtatott**: a valódi
detektálások 81,8%-a landolt a 0. barban, szemben a napi 79,8%-kal. A tömeg nem
oszlott szét.

De a fenti bontás megmondja, miért:

> **A 0. barra koncentrálódás annak a műterméke, hogy a piac zárva van.**

Ha a hír kereskedési időn kívül érkezik (az Item 2.02 esetében **85%+**), akkor
a **nyitóaukció az első pillanat, amikor egyáltalán reagálni lehet** — és élni is
fog vele. A késleltetés ott nem nulla, hanem **nem megfigyelhető**: alulról
korlátozza a piac zárvatartása.

Formálisan: a valódi késleltetés ilyenkor intervallumba esik — „valahol 0 és a
nyitásig hátralévő idő között" —, és ez az intervallum kereskedési időben mérve
**összeugrik nullára**. Nem információt mérünk, hanem a tőzsde nyitvatartását.

Amikor viszont a piac **nyitva van** `t0`-kor, előbukkan egy valódi
késleltetés-eloszlás: csak 40% oldódik meg azonnal, 60% később, ugyanazon a
kereskedési napon belül, ~2 óra mediánnal.

### 9.3 Az ár, amit ezért fizetünk

Három őszinte fenntartás, mind dokumentált:

**Kicsi a minta.** Az Item 2.02 eseményeknek csak **4,9%-a** esik kereskedési
időbe. Minden lényeges 8-K item bevonásával is ~1130 megfigyelt késleltetés
áll szemben ~11 500 cenzorálttal.

**Szelekció.** Az in-session események 11,6%-ban lépnek ki, a kereskedési időn
kívüliek 27,4%-ban. A cégek a **nagy híreket szándékosan zárás utánra időzítik**,
tehát az in-session események rendszeresen **kisebbek**. Az rajtuk mért késleltetés
nem feltétlenül általánosítható.

**Túlélési torzítás.** Egyik ingyenes adatforrás sem szolgáltat kivezetett cégek
árfolyamtörténetét (a TWTR, SIVB, FRC egyszerűen nem létezik). Az EDGAR
túlélési torzítás nélkül sorolja fel az eseményeket, de az árcsatlakozásnál a
torzítás visszajön. Hong, Lim és Stein (2000) szerint épp a **lassan diffundáló**
cégek tűnnek el — tehát a **késleltetés lefelé torzított és a szórása alulbecsült**,
azaz abba az irányba, ami hízeleg az eredménynek. Ez jelentve van, nem javítva.

### 9.4 Egy megjegyzés az órás sávról

Az órás gyertyák **nem felcserélhetők** egymással, tehát a $\sigma\sqrt{n}$
itt sokkal nagyobb hibát vét, mint a napi ~12%:

* a **0. slot** hordozza az egynapos rést — egyetlen „óra" kereskedési időben,
  ami ~17,5 óra naptári kockázatot tartalmaz;
* az **utolsó slot** csak 30 percet fed le;
* az intraday volatilitás ráadásul **U-alakú** (nyitáskor és záráskor nagyobb).

Ezért a sáv per-slot **kumulatív varianciaprofilból** épül:

$$\sigma(n) = \sqrt{\sum_{\text{az első } n \text{ slot}} \mathrm{Var}[\text{slot}]}$$

ami homoszkedasztikus slotok esetén **pontosan visszaadja** $\sigma\sqrt{n}$-t —
tehát nem új modell, hanem ugyanannak az általánosítása. Működik: az intraday
null **7,6-szoros** emelést ad (37,9% valódi kilépés 5% null ellen), szemben a
napi 5-szörössel.

---

## 10. Fogalomtár

| Fogalom | Jelentés | Hol |
|---|---|---|
| `t0` | Az esemény időpontja — az információ megérkezése | [3.](#3-q1-az-időbélyeg-kérdés) |
| $r_t$ | Napi hozam, $P_t/P_{t-1} - 1$ | [1.1](#11-hozam) |
| $\alpha, \beta$ | A piaci modell tengelymetszete és meredeksége | [2.2](#22-a-piaci-modell-mit-csinál-valójában-a-regresszió) |
| $R^2$ | A hozamvariancia hányadát magyarázza a piac (medián 0,11) | [2.2](#22-a-piaci-modell-mit-csinál-valójában-a-regresszió) |
| **AR** | Abnormális hozam — ami a piac magyarázata után marad | [2.3](#23-abnormális-hozam-ar-és-kumulált-abnormális-hozam-car) |
| **CAR** | Kumulált abnormális hozam, $\sum AR$ | [2.3](#23-abnormális-hozam-ar-és-kumulált-abnormális-hozam-car) |
| $\sigma_i(1)$ | A részvény napi abnormális hozamainak szórása | [2.2](#22-a-piaci-modell-mit-csinál-valójában-a-regresszió) |
| **Zajsáv** | $k \cdot \sigma_i(1)\sqrt{\tau}$ — meddig vándorol a CAR hír nélkül | [5.3](#53-a-megoldás-abszolút-sáv) |
| $k$ | A sáv szorzója, **3,34-re kalibrálva** 5% hamis riasztásra | [5.4](#54-a-k-kalibrálása-placebo-ablakokon) |
| $H$ | Horizont — 20 kereskedési nap (130 óra) | [6.](#6-q6-miért-20-kereskedési-nap) |
| **Placebo ablak** | Valódi időablak, ahol a cég nem adott be semmit | [5.4](#54-a-k-kalibrálása-placebo-ablakokon) |
| **Brown-híd** | Rögzített végpontú bolyongás; várható pályája egyenes | [5.2](#52-a-tiszta-zaj-h2-körüli-késleltetést-kap--a-brown-híd) |
| **Arcus-szinusz** | A bolyongás maximumhelyének U-alakú eloszlása | [5.6](#56-miért-csak-diagnosztika-a-csúcsig-eltelt-idő) |
| **Jobbról cenzorált** | „Legalább $H$-ig tartott" — nem hiányzó adat, nem $H$ | [7.1](#71-mi-a-cenzorálás) |
| $S(t)$ | Túlélésfüggvény, $P(T > t)$; nálunk $S(H) = 0{,}906$ | [7.3](#73-túlélésfüggvény-és-hazard) |
| $h(t)$ | Hazard, $P(T = t \mid T \ge t)$ — „most, ha eddig nem" | [7.3](#73-túlélésfüggvény-és-hazard) |
| **Kaplan–Meier** | Cenzorálást használó $S(t)$ becslő | [7.4](#74-kaplanmeier--kézzel-kiszámolva) |
| **Person-period** | Eseményenként egy sor intervallumonként → logit | [7.6](#76-diszkrét-idejű-hazard--közönséges-logisztikus-regresszió) |
| **Gyógyult hányad** | Akikkel soha nem történik meg (nálunk ~90%) | [7.7](#77-gyógyult-hányad-cure-fraction) |
| **C-index** | Rangsorolási pontosság; 0,5 = érmedobás | [7.8](#78-hogyan-mérjük-jó-e-a-modell) |
| $p$ | A megfigyelt kilépések valódi hatásnak tulajdonítható része (0,558) | [8.1](#81-a-keverékmodell) |
| **Dekonvolúció** | A mért null kivonása a megfigyeltből | [8.2](#82-a-dekonvolúció-binről-binre-kiszámolva) |
| **In-session** | `t0` kereskedési időben — az egyetlen mérhető részminta | [9.](#9-miért-az-in-session-minta-a-válasz) |

---

## 11. A projekt három visszatérő tanulsága

Ha az egészet három mondatra kell sűríteni:

1. **A veszélyes hibák nem szállnak el, hanem működnek.** A korrigálatlan split,
   a szivárgó jellemző, a rosszul kalibrált $k$, a kidobott cenzorált megfigyelés —
   egyik sem dob kivételt. Mind szép, magabiztos, hamis eredményt gyárt.
2. **A konstansokat mérni kell, nem feltételezni.** A $k = 2$ helyőrző 17,6%-os
   hamis riasztási rátát jelentett volna. A per-részvény sávskálázás ötletnek jó
   volt, amíg a stabilitási teszt meg nem ölte. Minden szám, ami ebben a
   dokumentumban vastagon van, mérésből származik.
3. **A null-eloszlás nem formalitás, hanem a fő mérőeszköz.** A placebo ablakok
   nélkül nem tudnánk, hogy a lassú farok zaj; nem tudnánk kalibrálni; nem tudnánk
   dekonvolválni; és nem tudnánk, hogy a bar 0-ra koncentrálódás a tőzsde
   nyitvatartása, nem a piac hatékonysága.

---

## Hivatkozások

- **Bernard & Thomas** (JAR 1989; JAE 1990) — PEAD: az ár nem azonnal árazza be a hírt
- **Hong & Stein** (JF 1999) — elmélet: fokozatos információterjedés
- **Roll** (JF 1984) — a vételi-eladási ár pattogása; innen az abnormális hozamok enyhe negatív autokorrelációja
- **Lévy** — arcus-szinusz törvények a bolyongás maximumhelyére
- [**Hong, Lim & Stein** (JF 2000)](https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00206) — empirikus: a momentum a mérettel élesen csökken, alacsony elemzői lefedettségnél erősebb
- [**DellaVigna & Pollet** (JF 2009)](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2009.01447.x) — pénteki bejelentés: 15%-kal gyengébb azonnali, 70%-kal erősebb késleltetett reakció
- [**Hirshleifer, Lim & Teoh** (JF 2009)](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2009.01501.x) — figyelemelterelés: több aznapi bejelentés → gyengébb azonnali reakció, erősebb drift
- [**Cohen, Malloy & Nguyen** (JF 2020)](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12885) — *Lazy Prices*: a beadványok szövegváltozása előrejelez, **havi** horizonton
- [**Loughran & McDonald** (JF 2011)](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2010.01625.x) — a Harvard-IV negatív szavak **73,8%-a** pénzügyi értelemben nem negatív
- [**SEC EDGAR** — beadványok státusza és határidők](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing)
