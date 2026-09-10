# Elméleti összefoglaló

Azokhoz a döntésekhez, amiket a Phase 0-ban elfogadtál, de a mögöttes érvelést még kérted:
a **Q1 időbélyeg-kérdés**, a **Q3 hatásdefiníció**, a **Q4 késleltetésdefiníció** és a **Q6 horizont**.
Az elején van egy rövid alapozás, mert e nélkül a többi nem áll össze.

---

## 0. Alapozás: miért nem használható a nyers hozam

Ha egy részvény 3%-ot emelkedik azon a napon, amikor az egész piac 3%-ot emelkedett, akkor
a részvény **nem reagált semmire**. A megfigyelt hozam két teljesen különböző dologból áll:
a piac egészének mozgásából, és abból, ami magával a céggel történt. Minket kizárólag a második érdekel.

A szétválasztás eszköze a **piaci modell** (market model). Az esemény *előtti* ablakon
— nálunk a `t0`-hoz képest a −250. és −30. kereskedési nap között — lefuttatunk egy sima OLS regressziót:

$$r_{i,t} = \alpha_i + \beta_i \, r_{m,t} + \varepsilon_{i,t}$$

ahol $r_{i,t}$ a részvény, $r_{m,t}$ a piaci index napi hozama. A $\beta_i$ azt méri, mennyire mozog
együtt a részvény a piaccal, az $\alpha_i$ pedig a szisztematikus eltolást.

Ezután az esemény körül **nem** illesztünk újra, hanem a becsült paraméterekkel megjósoljuk,
mennyi *lett volna* a hozam, ha semmi nem történik, és a maradékot nevezzük **abnormális hozamnak**:

$$AR_{i,t} = r_{i,t} - (\hat\alpha_i + \hat\beta_i \, r_{m,t})$$

Ez az ellentényezős (counterfactual) gondolat: „mennyi a tényleges hozam mínusz az, amit a piac
önmagában megmagyaráz". A **kumulált abnormális hozam** ennek az összege az esemény óta:

$$CAR(0,\tau) = \sum_{s=0}^{\tau} AR_{i,s}$$

Ez a `CAR` görbe a projekt egyetlen igazi mérőeszköze. Minden címke ebből készül.

**Miért a −30-nál áll le a becslési ablak?** Hogy az esetleges információszivárgás vagy előzetes
árazás („run-up") ne kerüljön bele az $\alpha,\beta$ becslésbe. Ha beleférne, a modell megtanulná
normálisnak tekinteni az eseményhez tartozó mozgást, és a maradék pont azt tüntetné el, amit mérni akarunk.

**Miért kell osztalék- és split-korrigált ár?** Egy 2:1 részvényfelaprózás nyers áron −50%-os
„hozamnak" látszik. Ez egyetlen napon akkora abnormális hozamot generálna, ami minden zajsávot
áttör, és a címkéző azonnal „hatást" jelezne. Korrigálatlan adaton a pipeline nem hibát dobna,
hanem magabiztosan rossz címkéket gyártana.

---

## 1. (Q1) Az időbélyeg-kérdés

Három különböző időpont létezik, és rendszeresen összekeverik őket:

| Mező | Mit jelent | Használható-e `t0`-nak |
|---|---|---|
| `filingDate` | A beadvány **hivatalos dátuma** — csak nap, óra nélkül | **Nem** |
| `acceptanceDateTime` | Amikor az EDGAR ténylegesen befogadta és közzétette | Általában igen |
| A sajtóközlemény ideje | Amikor az információ tényleg kikerült a hírügynökségi drótra | Ez lenne az igazi |

**A `filingDate` miért csapda.** Az EDGAR szabálya: ha a beküldés **17:30 ET előtt** indul,
a beadvány aznapi `filingDate`-et kap. Ha utána, akkor a következő munkanap 6:00 ET dátumát kapja,
és **csak másnap kerül közzétételre**. Vagyis a `filingDate` egy adminisztratív címke, nem egy időpont:
egy 17:29-kor és egy 09:15-kor beadott dokumentum ugyanazt a `filingDate`-et kapja, pedig
nyolc órányi kereskedés választja el őket. Napi felbontáson ez fél nap csúszás, órás felbontáson végzetes.

*(Kivétel: a 3-as, 4-es és 5-ös űrlapok — a bennfentes ügyletek — mentesülnek a 17:30-as határ alól,
és 22:00-ig még aznap közzétehetők. Ezért van a Form 4-nek szokatlanul tiszta időbélyege.)*

**És itt jön a rossz hír, ami a 2.02-es 8-K-ra vonatkozik.** Az `acceptanceDateTime` azt mondja meg,
mikor lett nyilvános **a beadvány** — nem azt, mikor lett nyilvános **az információ**. Egy gyorsjelentésnél
a sorrend jellemzően ez:

```
16:05  a sajtóközlemény kimegy a drótra   ← itt reagál a piac
16:47  a 8-K beérkezik az EDGAR-ra        ← ezt látjuk mi
```

Ha a 16:47-et vesszük `t0`-nak, akkor a hatás egy része **az eseményünk előtt** történik.
A címkéző ezt úgy látja, hogy a `CAR` már a nulladik pillanatban kint van a zajsávon —
azaz **nulla késleltetés**. Az egész eloszlásunk a gyors vég felé tolódik, és semmilyen hibaüzenet nem jelzi.
Ez a projekt legveszélyesebb néma hibája.

A lehetséges javítás — az EX-99.1 mellékletbe ágyazott sajtóközlemény saját időbélyegének kiparse-olása —
a Phase 1-ben eldöntendő kérdés. Az architektúrát nem befolyásolja, ezért halasztottuk.

---

## 2. (Q3) Mi számít „a hatásnak"

Két jelölt volt: a horizont végi `CAR_H`, vagy a csúcs `|CAR|`.

**A csúcs rossz becslendő mennyiség**, és ez tiszta matematika, nem ízlés kérdése. Egy zaj-bolyongás
maximuma **felfelé torzított a konstrukciójából adódóan**: még akkor is nő, ha a valódi hatás pontosan nulla,
mégpedig nagyjából $\sigma\sqrt{H}$ ütemben. Vagyis a csúcs `|CAR|` elsősorban azt méri, **meddig néztük**,
nem azt, **mennyi történt**. Ha a horizontot megduplázod, a „hatás" magától megnő. Ez nem mérőszám.

**A terminális `CAR_H` a helyes választás**, egyrészt mert torzítatlan, másrészt mert az egész
PEAD-irodalom pontosan ezt méri — így a mi számaink összevethetők az övékkel.

**A simítás miért nem kozmetika.** A `CAR_H` egyetlen zajos húzás. Ha az utolsó nap véletlenül
nagyot ugrik, az az egész eseményre elviszi a hatásbecslést. Ha `CAR_H` helyett az ablak
utolsó 5 napjának átlagát vesszük, a célszint szórása nagyjából $\sqrt{5}$-tel csökken,
miközben a jelentése lényegében ugyanaz marad. Egy szinte ingyenes lépés, ami egy önkényes
konstans törékenységét megszünteti.

---

## 3. (Q4) Mi a „késleltetés" — és miért nem az eredeti definíció

Az eredeti terv szerint: az első $\tau$, ahol $|CAR(0,\tau)| \ge p \cdot |CAR_H|$, $p = 0{,}5$-tel.
Ezzel két, egymástól független baj van.

### 3a. Ez a definíció soha nem tud cenzorálni

$\tau = H$-nál triviálisan igaz, hogy $|CAR(0,H)| = |CAR_H| \ge 0{,}5 \cdot |CAR_H|$.
Tehát az átlépés **mindig megtörténik** a horizonton belül. A jobbról cenzorált halmaz üres.
A Phase 4 teljes túléléselemzési gépezete — a Cox-modell, az AFT, a cenzorált likelihood —
így fölöslegessé válik, mert nincs mit cenzorálni.

### 3b. A tiszta zaj $H/2$ körüli késleltetést kap

Ez a súlyosabb. Vegyünk egy eseményt, aminek **nulla a valódi hatása**: a `CAR` egy sodródás nélküli
bolyongás. A Phase 2b zajsáv-szűrője viszont csak azokat tartja meg, ahol a `CAR_H` nagy —
azaz ahol a zaj véletlenül felhalmozódott.

Feltéve, hogy a végpont adott, a pálya egy **Brown-híd**, és a híd várható értéke:

$$\mathbb{E}[CAR(t) \mid CAR_H = a] = \frac{t}{H} \, a$$

Ez az $a/2$ szintet az ablak közepe táján metszi. Vagyis:

> **A valódi, nagy események gyorsan lezajlanak. A tiszta zaj-események, amik átcsúsznak
> a szűrőn, közepes késleltetés címkét kapnak.**

Egy modell tehát szépen teljesíthet úgy, hogy közben semmi mást nem tanul meg, mint azt,
hogy *„mekkora a valódi jel a zajhoz képest"* — ez egy magnitúdó-modell, késleltetés-jelmezben.
Pontosan az a fajta eredmény, ami jól néz ki és semmit nem ér.

### 3c. A megoldás: abszolút sáv

$$\tau_i = \min\{\tau : |CAR_i(0,\tau)| \ge k \cdot \sigma_i(\tau)\}$$

ahol $\sigma_i(\tau)$ a részvény **saját** esemény előtti bootstrap-szórása a $\tau$ hosszú CAR-okra.
Három dolgot nyerünk vele:

1. **A cenzorálás valódi lesz.** Ami nem lép ki a sávból $H$-ig, az őszintén jobbról cenzorált.
2. **Eltűnik a Brown-híd-műtermék**, mert a küszöb már nem függ attól a végponttól, amire szűrtünk.
3. **A $k$ kalibrálható, nem feltételezett.** Szimulálunk tiszta zaj-pályákat, és azt a $k$-t választjuk,
   ami mellett a hamis kilépés aránya $[0,H]$-n egy célértéket — mondjuk 5%-ot — ad.
   Így egy önkényes konstans helyett egy **mért** konstansunk lesz.

Figyeld meg, hogy $\sigma_i(\tau)$ nagyjából $\sqrt{\tau}$ szerint nő, tehát a sáv **kiszélesedik** —
és ez helyes, mert a zaj is így halmozódik.

### 3d. Miért csak diagnosztika a csúcsig eltelt idő

Sodródás nélküli bolyongásnál a maximum helye **arcus-szinusz eloszlású** (Lévy törvénye),
sűrűségfüggvénye $\frac{1}{\pi\sqrt{t(1-t)}}$. Ez U-alakú: a tömeg a **két végpontnál** torlódik.
Rossz címke — de kiváló **teszt**: ha a csúcsidő-eloszlásod arcus-szinusznak néz ki, akkor
az eseményeid zajból állnak. Ingyenes null-detektor.

---

## 4. (Q6) Miért 20 kereskedési nap

Egyetlen feszültség dönti el: **a zaj $\sqrt{H}$ szerint halmozódik, a valódi hatás nem.**

Ha a napi idioszinkratikus volatilitás $\sigma \approx 2\%$, akkor a kumulált zaj szórása:

| H | zajszint $\sigma\sqrt{H}$ |
|---|---|
| 5 nap | ~4,5% |
| 20 nap | ~8,9% |
| 60 nap | ~15,5% |

Egy tipikus 8-K néhány százalékot mozdít. Vagyis $H = 60$-nál (a klasszikus PEAD-ablak)
a zajpadló már **nagyobb, mint maga a jel** — az ablakot háromszorozod, a jel-zaj arányt rontod.

$H = 20$ mellett szól még, hogy egy cég ritkán ad be két lényeges anyagot egy hónapon belül,
tehát a Phase 2e szennyeződési kockázata is alacsonyabb. Amit cserébe elveszítünk:
a *Lazy Prices* típusú hatások **havi** horizonton élnek, azokat egy 20 napos ablak nem látja.
Ezt dokumentált korlátként fogadjuk el, nem nyújtjuk meg érte a horizontot.

---

## 5. (Q5/Q7) A cenzorálás — és miért ez dönti el a modellválasztást

**Jobbról cenzorált** megfigyelés az, ahol tudjuk, hogy az esemény *még nem következett be* $H$-ig,
de azt nem, hogy mikor fog. Ez **nem** hiányzó adat, és **nem** egyenlő $H$-val.

Ha a cenzorált eseteket kidobod: a nagy késleltetésűeket rendszeresen távolítod el, tehát
**lefelé torzítod** a becsült késleltetést. Ha $H$-nak veszed őket: azt állítod, hogy pont a horizonton
következtek be, ami sűrűsödést gyárt a végponton. Mindkettő némán hamis.

A helyes kezelés a likelihoodban van. Egy **megfigyelt** eseményre a sűrűséget használjuk,
egy **cenzorált** eseményre viszont csak annyit tudunk, hogy $T > H$ — tehát a túlélésfüggvényt:

$$\mathcal{L} = \prod_{i} \underbrace{f(t_i)^{\delta_i}}_{\text{megfigyelt}} \cdot \underbrace{S(t_i)^{1-\delta_i}}_{\text{cenzorált}}$$

ahol $\delta_i = 1$ ha megfigyelt. Ez az egyetlen képlet az egész projekt fogalmi közepe:
a cenzorált megfigyelés nem vész el, csak kevesebbet mond — „legalább eddig tartott" —,
és pontosan ennyivel járul hozzá.

**És innen jön a Q7 egyszerűsítése.** Ha a küszöb abszolút (3c), akkor a *„nem volt hatás"*
és a *„jobbról cenzorált"* halmaz **ugyanaz a halmaz**. Nem kell kétlépcsős modell:
egy túlélésmodell mindkettőt kezeli.

Egy őszinte fenntartás: a standard túléléselemzés feltételezi, hogy mindenkivel *előbb-utóbb*
megtörténik az esemény. Némelyik beadványban viszont tényleg nincs hír — azoknál soha nem lesz hatás.
Ezt hívják **gyógyult hányadnak** (cure fraction). Van rá empirikus teszt: illesszünk
Kaplan–Meier görbét. Ha $S(H)$ nullához tart, a sima cenzorálás rendben van. Ha jóval nulla fölött
beáll egy platóra, akkor valódi gyógyult hányad van, és a kétlépcsős modell visszatér —
de **bizonyíték alapján, nem feltételezésből.**

---

## Hivatkozások

- **Bernard & Thomas** (JAR 1989; JAE 1990) — PEAD: az ár nem azonnal árazza be a hírt
- **Hong & Stein** (JF 1999) — elmélet: fokozatos információterjedés
- [**Hong, Lim & Stein** (JF 2000)](https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00206) — empirikus: a momentum a mérettel élesen csökken, alacsony elemzői lefedettségnél erősebb
- [**DellaVigna & Pollet** (JF 2009)](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2009.01447.x) — pénteki bejelentés: 15%-kal gyengébb azonnali, 70%-kal erősebb késleltetett reakció
- [**Hirshleifer, Lim & Teoh** (JF 2009)](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2009.01501.x) — figyelemelterelés: több aznapi bejelentés → gyengébb azonnali reakció, erősebb drift
- [**Cohen, Malloy & Nguyen** (JF 2020)](https://onlinelibrary.wiley.com/doi/abs/10.1111/jofi.12885) — *Lazy Prices*: a beadványok szövegváltozása előrejelez, **havi** horizonton
- [**Loughran & McDonald** (JF 2011)](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2010.01625.x) — a Harvard-IV negatív szavak **73,8%-a** pénzügyi értelemben nem negatív
- [**SEC EDGAR** — beadványok státusza és határidők](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing)
