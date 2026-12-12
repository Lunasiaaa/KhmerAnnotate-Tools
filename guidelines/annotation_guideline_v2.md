# KhmerAnnotate Annotation Guideline v2.2

**Status:** v2.2 (12 Dec 2026). Adds the decisions made during curation of the main set. Rules marked **(v2.2)** are new or changed. Annotators labelled under v2.1; dataset v1.3, the curated version, follows v2.2 (Section 9). See Section 10 for the change log.

## 1. Overview

This guideline defines how named entities are annotated in the KhmerAnnotate corpus, a Khmer named entity recognition (NER) dataset built from VOA Khmer news. Annotators mark every mention of a person, location or organization name. The annotated data is used to train and evaluate Khmer NER models.

- **Data:** VOA Khmer sentences, pre-segmented into words: a 60-sentence pilot (done) and a 2,000-sentence main set in 40 files of 50 sentences.
- **Tool:** INCEpTION. Annotators select a span (the words that make up a name) and assign one label. Shortcut keys: `1` = PER, `2` = LOC, `3` = ORG.
- **Scheme:** flat (non-nested), word-level NER. Annotators mark spans in INCEpTION; the export (WebAnno TSV 3) is converted to IOB2 tags for the final dataset. `B-` marks the first word of a name, `I-` each following word of the same name, and `O` every word outside a name.
- **Consistency:** two annotators labeling the same sentence should produce the same result. Where these rules do not decide a case, annotators make a best guess and move on (Section 8).

**Basis.** These rules follow the [Universal NER (UNER) annotation guidelines](https://www.universalner.org/guidelines/) (Mayhew et al., 2024). Rules marked *(Khmer addition)* or *(project decision)* are specific to this project.

## 2. Entity types

The scheme has three labels. All other words are left unlabeled (`O`).

| Label | Definition | Examples |
|---|---|---|
| **PER** | Name of a person, Khmer or foreign, in Khmer or Latin script | ហ៊ុន ម៉ាណែត · កឹម សុខា · ត្រាំ · Mark Harmon |
| **LOC** | Name of a place: country, province, city, village, river, mountain, region, or a named building, site or facility (temple, market, airport, hospital, road, palace, prison, dam, power plant) | កម្ពុជា · ភ្នំពេញ · បាងកក · ថៃ · មេគង្គ · អង្គរវត្ត · ផ្សារធំថ្មី |
| **ORG** | Name of an organization: ministry, named government body, parliament or senate, political party, company or brand, NGO, school, university, court, news outlet, sports club, international organization | ក្រសួងសុខាភិបាល · គណបក្សប្រជាជនកម្ពុជា · អាស៊ាន · អ.ស.ប. · VOA · ក្រុមហ៊ុន Nvidia |

**Named entity vs common noun.** A named entity refers to one specific, identifiable person, location or organization. A common noun can refer to any member of a class and is not labeled.

| Text | Label | Reason |
|---|---|---|
| រដ្ឋមន្ត្រី (minister) | O | Common noun: any minister |
| ហ៊ុន ម៉ាណែត | PER | One specific person |
| ខេត្ត (province) | O | Common noun: any province |
| កំពត | LOC | One specific province |

**Label by what it is, not by what it does (project decision).** A country, city or other place is **always LOC**, even when the sentence says it votes, decides, announces or acts. An organization is always ORG. The same name therefore gets the same label in every sentence.

## 3. General rules

**3.1 Label every mention.** Each occurrence of a name is annotated, including repeated mentions within one sentence.

- [ហ៊ុន ម៉ាណែត]PER បានជួប [ស៊ី ជីនពីង]PER … [ហ៊ុន ម៉ាណែត]PER ក៏បាន…
- [អាស៊ាន]ORG … មេដឹកនាំ [អាស៊ាន]ORG ខ្លះ

**3.2 Span boundaries.** A span starts at the first word of the name and ends at its last word. Spaces inside the name are part of the span. Spaces, punctuation, brackets ( ) and quotation marks (« ») before or after the name are excluded.

- Correct: [ហ៊ុន ម៉ាណែត] · Incorrect: [ហ៊ុន] ម៉ាណែត (span too short)
- Correct: [Mark Harmon] បាន · Incorrect: [Mark Harmon បាន] (span too long)
- Correct: «[ភ្នំពេញ]» · Incorrect: [«ភ្នំពេញ»] (quotation marks included)
- Correct: ( [CNRP] ) · Incorrect: [( CNRP )] (brackets included)
- **(v2.2)** Exception: the dots of an abbreviation are part of it, including the final dot: [អ.ស.ប.] · [ស.រ.អា.] (4.4). Khmer sentences end with ។, never with "."

**3.3 One label per mention.** Each mention receives exactly one label: PER, LOC or ORG, never two.

**3.4 No nested entities.** When a name contains another name, only the outermost span is labeled (UNER).

- [សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ]ORG: ភ្នំពេញ is not labeled separately.
- [ធនាគារជាតិនៃកម្ពុជា]ORG: កម្ពុជា is not labeled separately.

**3.5 Numerals within names.** Numerals that are part of the name are included in the span (UNER).

- [ផ្លូវជាតិលេខ៥]LOC (National Road 5) · [G20]ORG

**3.6 Adjacent names.** Consecutive or coordinated names are annotated as separate spans, including when joined by និង (and) (UNER).

- [បាងកក]LOC ប្រទេស [ថៃ]LOC: two spans
- [កម្ពុជា]LOC និង [ថៃ]LOC: two spans

**3.7 Names split by segmentation.** The word segmenter may split one name into several tokens. Select all tokens of the name and assign a single label. INCEpTION snaps a selection to whole words, so check the highlight before choosing a label. If a token boundary makes a correct span impossible, label as closely as possible and move on.

- ហ៊ីល | ឡារី | គ្លីនតុន (Hillary Clinton) → one PER span
- **(v2.2)** If the segmenter glued a type word or another word to the name (e.g. ឃុំខ្លុង | ពពក), keep the closest span; do not drop the name. Known exception: New Delhi, where the last letter of the name is glued to the next word: [ញូ ដែល ីរារាំង]LOC.

**3.8 Sentence-level context only.** Decide from the sentence alone; do not consult the source article. If the sentence is insufficient, make a best guess and move on (Section 8).

## 4. Khmer-specific rules

**4.1 Titles, honorifics and roles are excluded (UNER).** Titles such as លោក or ឯកឧត្តម express a form of address, not identity. Label only the personal name.

| Text | Span |
|---|---|
| លោក កឹម សុខា | កឹម សុខា → PER |
| សម្តេចតេជោ ហ៊ុន សែន | ហ៊ុន សែន → PER |
| លោកជំទាវ ឃួន សុដារី | ឃួន សុដារី → PER |
| នាយករដ្ឋមន្ត្រី ហ៊ុន ម៉ាណែត | ហ៊ុន ម៉ាណែត → PER |
| ព្រះតេជគុណ សឺន ហាយ | សឺន ហាយ → PER |
| ប្រធានាធិបតី Donald Trump | Donald Trump → PER |
| លោកស្រី Janet Yellen | Janet Yellen → PER |

**(v2.2)** Role words before an organization stay outside too: អគ្គនាយក[ធនាគារជាតិនៃកម្ពុជា]ORG (director-general of the National Bank).

Common titles: លោក, លោកស្រី, អ្នកស្រី, កញ្ញា, ឯកឧត្តម, សម្តេច, សម្តេចតេជោ, លោកជំទាវ, ព្រះករុណា, ព្រះតេជគុណ, បណ្ឌិត, វេជ្ជបណ្ឌិត, and role titles such as នាយករដ្ឋមន្ត្រី, រដ្ឋមន្ត្រី, ប្រធាន, អភិបាល, អ្នកនាំពាក្យ, ឯកអគ្គរដ្ឋទូត.

**4.2 Location type words are excluded (Khmer addition).** Words such as ខេត្ត (province) or ប្រទេស (country) classify a location rather than name it. Label only the proper name.

| Text | Span |
|---|---|
| ប្រទេសថៃ | ថៃ → LOC |
| ខេត្តកំពង់ចាម | កំពង់ចាម → LOC |
| ទីក្រុងម៉ូស្គូ | ម៉ូស្គូ → LOC |
| ក្រុងសៀមរាប | សៀមរាប → LOC |
| ស្រុកព្រៃនប់ | ព្រៃនប់ → LOC |
| ទន្លេមេគង្គ | មេគង្គ → LOC |
| **(v2.2)** រដ្ឋ Florida · រដ្ឋធានីវ៉ាស៊ីនតោន | Florida · វ៉ាស៊ីនតោន → LOC |
| **(v2.2)** តំបន់អាស៊ី · កោះតៃវ៉ាន់ · មហាសមុទ្រអាត្លង់ទិច | អាស៊ី · តៃវ៉ាន់ · អាត្លង់ទិច → LOC |

Excluded type words: ប្រទេស, ខេត្ត, ក្រុង, ទីក្រុង, រាជធានី, ស្រុក, ខណ្ឌ, ឃុំ, សង្កាត់, ភូមិ, ទន្លេ, and **(v2.2)** រដ្ឋ (state), រដ្ឋធានី (capital), តំបន់ (region/area), កោះ (island), មហាសមុទ្រ (ocean), ជ្រលង (valley), ប្រជុំកោះ (archipelago).

**Exception:** the type word is retained when the name is not used without it, or means something else without it:

- [ទន្លេសាប]LOC (Tonle Sap)
- **(v2.2)** [កោះពេជ្រ]LOC (ពេជ្រ alone = "diamond") · [កោះកុង]LOC (province name) · [ភ្នំតាម៉ៅ]LOC · [ជ្រោយចង្វារ]LOC
- **(v2.2)** [ឧបទ្វីបកូរ៉េ]LOC (កូរ៉េ alone = Korea) · [មហាសមុទ្រឥណ្ឌា]LOC (ឥណ្ឌា alone = India)
- **(v2.2)** Directions that are part of the name stay inside: [សមុទ្រចិនខាងត្បូង]LOC · [កូរ៉េខាងជើង]LOC
- **(v2.2)** [សាធារណរដ្ឋអាហ្វ្រិកកណ្ដាល]LOC (part of the country's name)

Words that are part of a country's own name stay inside: [សហរដ្ឋអាមេរិក]LOC (United States).

**4.3 Organization type words are included (Khmer addition).** In Khmer, the type word is normally part of an organization's official name. This is consistent with UNER, which includes "Co." and "Ltd." in company names.

| Text | Span |
|---|---|
| ក្រសួងសុខាភិបាល | whole → ORG |
| គណបក្សប្រជាជនកម្ពុជា | whole → ORG |
| ក្រុមហ៊ុន OCIC | whole → ORG |
| អង្គការអូតង់ (NATO) | whole → ORG |
| ធនាគារជាតិនៃកម្ពុជា | whole → ORG |
| តុលាការកំពូល | whole → ORG |
| **(v2.2)** អង្គការលីកាដូ · សមាគមអាដហុក · សមាគមអាស៊ាន | whole → ORG |

**(v2.2)** The type word must come **directly before** the name. If a description stands between them, label only the name (4.7).

**4.4 Abbreviations and acronyms** are labeled as the entity they stand for: អ.ស.ប. (UN) → ORG · គ.ជ.ប. (NEC) → ORG · ASEAN / អាស៊ាន → ORG.

- **(v2.2)** [ស.រ.អា.] (USA) is a country → **LOC**.
- **(v2.2)** Spelling variants get the same label: គ.ជ.ប. · គ.ជ.ប · គជប all → ORG. The final dot is inside the span (3.2).

**4.5 Latin-script names** follow the same rules: Mark Harmon → PER · Melbourne → LOC · Reuters → ORG.

**4.6 A name and its translation or acronym are two spans (project decision).** When a Khmer name is followed by its English name or acronym, label each separately and keep brackets outside.

- [គណបក្សសង្គ្រោះជាតិ]ORG ( [CNRP]ORG )
- [អង្គការសម្រាប់កិច្ចសហប្រតិបត្តិការសុវត្ថិភាពនៅអឺរ៉ុប]ORG [OSCE]ORG
- [អីរី កានីកូ]PER ( [Eri Kaneko]PER )
- **(v2.2)** [វីអូអេ]ORG [សំឡេងសហរដ្ឋអាមេរិក]ORG (VOA + its Khmer translation)

**4.7 A description before a name is not part of it (project decision).** If the Khmer words before an English name only describe what kind of organization it is, label only the name. Label the Khmer words too only if they name one specific organization on their own.

- ក្រុមអង្គការការពារសិទ្ធិមនុស្សអន្តរជាតិ [The Observatory]ORG ("an international human rights group, The Observatory")
- អង្គការជនភៀសខ្លួន [Refugees International]ORG ("the refugee organization Refugees International")
- **(v2.2)** អង្គការ [Amnesty International]ORG · អង្គការ [IHS]ORG: "Organization" is not in their real names.
- **(v2.2)** The same applies before a Khmer-script name when a description stands between the type word and the name: អង្គការការពារសិទ្ធិមនុស្ស [លីកាដូ]ORG · សមាគមការពារសិទ្ធិមនុស្ស [អាដហុក]ORG

**Exception: the Khmer word translates part of the real name.** If the organization's real name contains that word (Council, Party, Ministry…), it is a type word and stays inside the span (4.3): [ក្រុមប្រឹក្សា ACC]ORG, because ACC is the American Chemistry *Council*. Test: does the word appear in the organization's full name? Yes → include it. No → it is only a description → leave it out.

- **(v2.2)** [ក្រុមហ៊ុន Chevron]ORG (Chevron *Corporation*) · [សាកលវិទ្យាល័យ Johns Hopkins]ORG (Johns Hopkins *University*) · [សាកលវិទ្យាល័យ Oxford]ORG (*University* of Oxford) · [តុលាការ ICC]ORG (International Criminal *Court*) · [សហជីបកម្ពុជា CCU]ORG (*Cambodian* Confederation of *Unions*)
- **(v2.2)** ក្រុមហ៊ុន directly before a company name is always inside, because a company's legal name contains Co., Corp., Ltd, PLC or Group: [ក្រុមហ៊ុន AstraZeneca]ORG · [ក្រុមហ៊ុន KrisEnergy Group]ORG.
- **(v2.2)** Names without the word stay outside: អង្គការ [Unicef]ORG (United Nations Children's *Fund*) · អង្គការ [C4ADS]ORG.
- **(v2.2)** This test is for Latin-script names only. A Khmer-script name with the type word directly before it follows 4.3 (whole span), so the two scripts can differ: [អង្គការយូនីសេហ្វ]ORG but អង្គការ [Unicef]ORG.
- **(v2.2)** The same test applies to media words (ទូរទស្សន៍ TV, វិទ្យុ radio, កាសែត newspaper): [ទូរទស្សន៍ CCTV]ORG (China Central *Television*), but កាសែត [The New York Times]ORG · ទូរទស្សន៍ [CNN]ORG · ទូរទស្សន៍ [CBS News]ORG.

**4.8 "Of X" inside an organization name (project decision).** If "of X" is part of the organization's official name (it would appear on the organization's own logo or letterhead), it stays inside the ORG span. If it only tells the reader which country the organization belongs to, it is a separate LOC span.

- [ធនាគារជាតិនៃកម្ពុជា]ORG (National Bank of Cambodia): one span
- [ក្រសួងអភិវឌ្ឍសង្គម និងសន្តិសុខប្រជាពលរដ្ឋ]ORG របស់ប្រទេស[ថៃ]LOC (Thailand's ministry): two spans
- **(v2.2)** [ក្រសួងការបរទេស]ORG[កម្ពុជា]LOC · [ព្រឹទ្ធសភា]ORG[សហរដ្ឋអាមេរិក]LOC · [ក្រុមប្រឹក្សាសន្តិសុខជាតិ]ORG[សហរដ្ឋអាមេរិក]LOC · [ធនាគារកណ្ដាល]ORG[ស.រ.អា.]LOC · [តុលាការកំពូល]ORG[កម្ពុជា]LOC · [ក្រសួងសន្តិសុខមាតុភូមិ]ORG[សហរដ្ឋអាមេរិក]LOC
- **(v2.2)** Official names that include the country stay whole: [សហជីបសេរីកម្មករនៃព្រះរាជាណាចក្រកម្ពុជា]ORG · [សមាគមរោងចក្រកាត់ដេរនៅកម្ពុជា]ORG (GMAC)

When unsure, use two spans.

**4.9 Councils, committees and other bodies (project decision, v2.2).**

1. **Body + its owner or purpose = one ORG span** when the owner is an organization, not a country:
   - [ក្រុមប្រឹក្សាសន្តិសុខអង្គការសហប្រជាជាតិ]ORG · [ក្រុមប្រឹក្សាសិទ្ធិមនុស្ស អ.ស.ប.]ORG
   - [គណៈកម្មការទី២នៃរដ្ឋសភា]ORG · [គណៈអចិន្ត្រៃយ៍នៃរដ្ឋសភា]ORG
   - [ក្រុមប្រឹក្សាជាតិប្រាក់ឈ្នួលអប្បបរមា]ORG · [ក្រុមប្រឹក្សាសហប្រតិបត្តិការឈូងសមុទ្រ]ORG (Gulf Cooperation Council)
   - If the owner is a country, split it off (4.8).
2. **Local court or town hall + city = one ORG span** (the city is part of the official name): [សាលាដំបូងរាជធានីភ្នំពេញ]ORG · [តុលាការក្រុងភ្នំពេញ]ORG · [សាលាក្រុងបាងកក]ORG · [សាលារាជធានី]ORG (Phnom Penh City Hall).
3. **No name, owner or city → no label:** សាលាក្រុង, ធនាគារកណ្ដាល, តុលាការ, ពន្ធនាគារ, សហជីព, គណបក្សប្រឆាំង, "a peace commission". A country after a word for many bodies is still not a name: តុលាការ[កម្ពុជា]LOC ("Cambodia's courts"). A country has one central bank, so ធនាគារកណ្ដាល + country is ORG + LOC (4.8). An informal group described by its task is not a body: ក្រុមតាក់តែងរដ្ឋធម្មនុញ្ញ ("the constitution drafting group") → O.
4. **Part of a court:** a chamber (ក្រុមប្រឹក្សាជំនុំជម្រះ) is not labelled; label the court it belongs to.
5. **Ministries:** a ministry name is ORG as written, short or full: [ក្រសួងអប់រំ]ORG · [ក្រសួងសាធារណការនិងដឹកជញ្ជូន]ORG. A country after it is a separate LOC (4.8).

## 5. Ambiguous cases

### 5.1 Country and city names in any position (project decision)

**A country or city name is LOC wherever it appears:** as the subject of a sentence, next to a title, inside a longer phrase, or after "of". Only two exceptions:

1. It is part of an organization's official name (4.8, 3.4): it stays inside the ORG span.
2. It is part of a currency, language or nationality word: no label.

| Text | Label | Reason |
|---|---|---|
| ប្រទេស[រុស្ស៊ី]LOC … [បេឡារុស្ស]LOC [ស៊ីរី]LOC [កូរ៉េខាងជើង]LOC និង[អេរីទ្រា]LOC បានប្រឆាំង (opposed the resolution) | LOC | Countries are LOC even when they vote or act |
| ថ្កោលទោសទីក្រុង[ម៉ូស្គូ]LOC (condemning Moscow) | LOC | City used for its government is still LOC |
| ឯកអគ្គរដ្ឋទូត[សហរដ្ឋអាមេរិក]LOC (US ambassador) | LOC | Country next to a title; the title is not labeled |
| ប្រធានាធិបតី[អាមេរិក]LOC (US president) | LOC | Same |
| អាជ្ញាធរ[កម្ពុជា]LOC និង[វៀតណាម]LOC (Cambodian and Vietnamese authorities) | LOC | "Authorities" is a common noun |
| រដ្ឋាភិបាលក្រុង[ប៉េកាំង]LOC (the Beijing government) | LOC | "Government" alone is a common noun |
| ពលរដ្ឋ[កម្ពុជា]LOC (Cambodian citizens) · ដែនទឹក[កម្ពុជា]LOC (Cambodian waters) | LOC | Name inside a phrase still refers to the country |
| ក្រមព្រហ្មទណ្ឌ[ថៃ]LOC (Thai Criminal Code) | LOC | Laws get no label, but the country inside does |
| សន្ធិសញ្ញាទីក្រុង[ប៉ារីស]LOC (the Paris treaty) | LOC | Treaties get no label, but the city inside does |
| ក្រុមហ៊ុន[ជប៉ុន]LOC (Japanese companies) | LOC | Generic "companies" + country |
| **(v2.2)** យោធា[ឥណ្ឌា]LOC · កងទ័ព[ស.រ.អា.]LOC · រដ្ឋបាលរបស់ប្រធានាធិបតី[អាមេរិក]LOC · ព្រលានយន្តហោះ[ហូឡង់]LOC · សាកលវិទ្យាល័យនៅ[សហរដ្ឋអាមេរិក]LOC | LOC | Generic "military", "army", "administration", "airports", "a university" + country |
| **(v2.2)** [កម្ពុជាប្រជាធិបតេយ្យ]LOC | LOC | A historical state name is LOC like any country |
| **(v2.2)** ព្រំដែន[កម្ពុជា]LOC[វៀតណាម]LOC · ព្រំដែនខ្មែរ[ថៃ]LOC | LOC | A border is not a named place; the countries are LOC (ខ្មែរ = nationality, no label) |
| ដុល្លារសហរដ្ឋអាមេរិក (US dollars) · ភាសាខ្មែរ · ជនជាតិចិន · សញ្ជាតិអាមេរិកាំង · ម្ហូបថៃ | O | Currency, language, nationality or style word |

### 5.2 Buildings, sites and organizations

Label by type, not by what the sentence says the name does:

- Buildings and sites (temples, pagodas, markets, airports, stadiums, hospitals, hotels, roads, palaces) → **LOC**, e.g. [មន្ទីរពេទ្យកាល់ម៉ែត]LOC, [វិមានសន្តិភាព]LOC.
- Schools, universities, courts, ministries, companies, parties, sports clubs → **ORG**, e.g. [ភ្នំពេញក្រោន]ORG (Phnom Penh Crown).
- **(v2.2)** Named facilities (prisons, dams, power plants, nuclear sites) → **LOC, type word inside**: [ពន្ធនាគារព្រៃស]LOC · [រោងចក្រថាមពល Zaporizhzhia]LOC · [ទំនប់វារីអគ្គិសនីសាយ៉ាប៊ូរី]LOC.
- **(v2.2)** A factory named after its company → the company is **ORG**, រោងចក្រ outside: រោងចក្រ [R.G Footwear]ORG.
- **(v2.2)** Specific buildings: [សេតវិមាន]LOC (White House) · [វិមានរដ្ឋសភា]LOC. But មន្ទីររដ្ឋសភា ("at the National Assembly") → [រដ្ឋសភា]ORG, មន្ទីរ outside.
- **(v2.2)** Embassies are institutions → **ORG**: [ស្ថានទូតកម្ពុជាប្រជាធិបតេយ្យ]ORG.
- **(v2.2)** Pagodas: [វត្តគូសាង]LOC (type word inside, like other named sites)

Heuristic: if the entity had a Wikipedia article, would it describe a place or an organization?

### 5.3 Other cases

| Case | Rule | Examples |
|---|---|---|
| Government | The common noun is not labeled. Only the full official name of a government is ORG. | រដ្ឋាភិបាល → O · រដ្ឋាភិបាល[កម្ពុជា]LOC · [រាជរដ្ឋាភិបាលកម្ពុជា]ORG · **(v2.2)** រាជរដ្ឋាភិបាល alone → O |
| National parliament or senate | A specific country's parliament or senate is ORG. | [សភា]ORG (Congress) · [រដ្ឋសភា]ORG · [ព្រឹទ្ធសភា]ORG · **(v2.2)** [រដ្ឋសភាជាតិ]ORG · សមាជិក[សភា]ORG |
| A type of body, not one body | Not labeled. | ក្រុមប្រឹក្សាឃុំសង្កាត់ (commune councils) → O |
| Events (summits, elections, festivals) | The event is not labeled; names inside it are. | កិច្ចប្រជុំកំពូល[អាស៊ាន]ORG |
| Company vs product | The company is ORG; the product is not labeled. | ក្រុមហ៊ុន Apple → ORG · ទូរស័ព្ទ iPhone → O |
| **(v2.2)** Brands and platforms | A brand or platform is the company → ORG. | [ហ្វេសប៊ុក]ORG (ទំព័រ outside) · [Twitter]ORG · [BMW]ORG · [BYD]ORG |
| Khmer Rouge | Always ORG, also in "Khmer Rouge leaders". | អតីតមេដឹកនាំ[ខ្មែរក្រហម]ORG · **(v2.2)** របប[ខ្មែរក្រហម]ORG (របប outside) |
| **(v2.2)** Khmer Rouge tribunal | One ORG span, a different entity from the Khmer Rouge. | [តុលាការខ្មែរក្រហម]ORG |
| **(v2.2)** Party names shortened in a list or used for members | Still ORG; ពួក outside. Democracy as a system stays O (6). | [គណបក្សសាធារណរដ្ឋ]ORG និង[ប្រជាធិបតេយ្យ]ORG ("the Republican and Democratic parties") · ពួក[ប្រជាធិបតេយ្យ]ORG ("the Democrats") |
| **(v2.2)** Islamic State | ORG; ពួក/ក្រុម before it are outside. | ពួក[រដ្ឋឥស្លាម]ORG · ក្រុម[រដ្ឋឥស្លាម]ORG |
| **(v2.2)** Palestinian Authority | The official governing body is ORG. | [អាជ្ញាធរប៉ាឡេស្ទីន]ORG |
| **(v2.2)** កណ្ដាល | LOC only as the province, directly after ខេត្ត; otherwise it means "central". | ខេត្ត[កណ្ដាល]LOC · ធនាគារកណ្ដាល → O |
| News outlets | ORG, including VOA itself | VOA · វីអូអេ · Reuters · **(v2.2)** CCTV → ORG |
| Role + organization | Label only the organization, not the role. | សហចៅក្រមស៊ើបអង្កេត[អ.ស.ប.]ORG · អ្នកនាំពាក្យ[អ.ស.ប]ORG |
| A generic word before a building name | Not part of the name unless the whole phrase is the name. | ព្រះវិហារ Cathedral (the cathedral) → O |

Cases not resolved by the above: make a best guess and move on (Section 8).

## 6. Never label these

- **Pronouns and generic references:** គាត់, យើង (we), ខ្ញុំ, លោក (alone), ប្រជាពលរដ្ឋ, ជនរងគ្រោះ (victims), អ្នករិះគន់ (critics), អង្គការក្រៅរដ្ឋាភិបាល (NGOs), ក្រុមហ៊ុន (alone), ក្រសួង (alone), រដ្ឋាភិបាល (alone), អាជ្ញាធរ (alone), អន្តរជាតិ (the international community), **(v2.2)** សហគមន៍អន្តរជាតិ, អង្គការសង្គមស៊ីវិល (civil society), គណបក្សប្រឆាំង (the opposition), គណបក្សកាន់អំណាច (the ruling party), សហជីព (alone)
- **Titles and roles without a name:** នាយករដ្ឋមន្ត្រី, រដ្ឋមន្ត្រី, ចៅក្រម, ព្រះសង្ឃ (monk), ឯកអគ្គរដ្ឋទូត (ambassador). Label only the names inside a role phrase (5.1).
- **(v2.2) Religious epithets:** ព្រះសម្មាសម្ពុទ្ធ (the Buddha as a title)
- **Abstract nouns:** បរិស្ថាន (environment), សេដ្ឋកិច្ច, នយោបាយ, ប្រជាធិបតេយ្យ (democracy)
- **Dates and times:** ខែវិច្ឆិកា, ឆ្នាំ២០១៩, **(v2.2)** ៧ មករា (a date used as a holiday name)
- **Numerical expressions** (quantities, money, percentages): ២០ ភាគរយ, ១០០ ដុល្លារ, លានដុល្លារ
- **Nationalities, languages, religions:** ខ្មែរ, អាមេរិកាំង, ព្រះពុទ្ធសាសនា, **(v2.2)** ឥស្លាម, and អារ៉ាប់ used as an adjective (ប្រទេសអារ៉ាប់ = "an Arab country")
- **(v2.2) Ethnic and religious groups:** ខ្មែរក្រោម, Yazidi, Shi'ite, Hispanic
- **Laws, treaties, products, events, projects:** ច្បាប់ស្តីពី…, iPhone, ការបោះឆ្នោត (names inside them are still labeled). **(v2.2)** Also:
  - schemes and programmes: EBA, GSP, PPP, MPP, radio programmes (ហេឡូវីអូអេ; in « Hello [VOA]ORG » only the outlet is labelled), apps
  - agreements: COC, FLEGT VPA, TPP
  - laws: FCPA, FEPA, DACA, រដ្ឋធម្មនុញ្ញ
  - weapons, ships and flights: THAAD, USS Fitzgerald, ACX Crystal, MH17
  - technologies and technical terms: EP (electric propulsion), AI
  - statue and artwork titles: រូបចម្លាក់ «ព្រះស្កន្ទគង់លើក្ងោក»
- **Directions and unnamed areas:** ភាគខាងជើង, តាមព្រំដែន, **(v2.2)** តំបន់ពាយ័ព្យ (unless the direction is part of a name, 4.2)

## 7. Worked examples

Notation: `[span]LABEL` marks an annotated span; all text outside brackets is `O`. Examples 6 to 10 come from the pilot.

**Example 1: titles excluded (4.1)**

> សម្តេចមហាបវរធិបតី [ហ៊ុន ម៉ាណែត]PER បានជួបជាមួយ លោក [ចូ បៃដិន]PER

- IOB2 output: ហ៊ុន `B-PER` · ម៉ាណែត `I-PER` · ចូ `B-PER` · បៃដិន `I-PER`; all other words `O`.

**Example 2: organization type word included (4.3)**

> [ក្រសួងសុខាភិបាល]ORG បានប្រកាសថា…

**Example 3: location type word excluded (4.2)**

> ភ្លៀងធ្លាក់ខ្លាំងនៅខេត្ត[សៀមរាប]LOC

**Example 4: no nested entities (3.4)**

> និស្សិតនៃ [សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ]ORG

**Example 5: adjacent names (3.6)**

> កិច្ចប្រជុំរវាង [កម្ពុជា]LOC [ថៃ]LOC និង [ឡាវ]LOC

**Example 6: countries that act are still LOC (5.1)**

> …ថ្កោលទោសទីក្រុង[ម៉ូស្គូ]LOC … បានប្រឆាំង … ប្រទេស[រុស្ស៊ី]LOC … [បេឡារុស្ស]LOC [ស៊ីរី]LOC [កូរ៉េខាងជើង]LOC និង[អេរីទ្រា]LOC។

- The pilot annotators split on this sentence (LOC vs ORG). Under v2 every country here is LOC, and ទីក្រុង and ប្រទេស stay outside the spans.

**Example 7: organization + its country (4.8)**

> [ក្រសួងអភិវឌ្ឍសង្គម និងសន្តិសុខប្រជាពលរដ្ឋ]ORG របស់ប្រទេស[ថៃ]LOC …

- The ministry is ORG; "of Thailand" only says whose ministry it is, so ថៃ is a separate LOC span.

**Example 8: organization, person and translation (4.6, 5.3)**

> អ្នកនាំពាក្យ[អ.ស.ប]ORG [អីរី កានីកូ]PER ( [Eri Kaneko]PER ) …

- The role word អ្នកនាំពាក្យ is not labeled. The Khmer and English spellings of the name are two spans; brackets stay outside.

**Example 9: description + English name (4.7)**

> ក្រុមអង្គការការពារសិទ្ធិមនុស្សអន្តរជាតិ [The Observatory]ORG … [រាជរដ្ឋាភិបាលកម្ពុជា]ORG …

- Only the actual name is labeled. The full official name of the government is ORG.

**Example 10: names inside phrases (5.1)**

> …ដឹកជនជាតិចិន … ដែនទឹក[កម្ពុជា]LOC … អាជ្ញាធរ[កម្ពុជា]LOC និង[វៀតណាម]LOC …

- ជនជាតិចិន (Chinese nationals) is a nationality word: no label. Cambodia in "Cambodian waters" and both countries in "authorities" are LOC.

**Example 11: uncertain case, guess and move on (Section 8)**

> …បានទៅលេង [ផ្សារធំថ្មី]LOC

- If it is unclear whether a phrase is a proper name or a description, assign the best-guess label and move on.

**Example 12 (v2.2): council + owner, court + city (4.9)**

> … [ក្រុមប្រឹក្សាសន្តិសុខអង្គការសហប្រជាជាតិ]ORG … ប្រធានក្រុមប្រឹក្សាជំនុំជម្រះនៃ[តុលាការក្រុងភ្នំពេញ]ORG …

- The council and its owner (the UN) are one span. The court chamber is not labelled; the court with its city is one ORG span, and ភ្នំពេញ is not labelled separately (3.4).

**Example 13 (v2.2): type word directly before a name vs a description in between (4.3, 4.7)**

> [អង្គការលីកាដូ]ORG … អង្គការការពារសិទ្ធិមនុស្ស[លីកាដូ]ORG … អង្គការ [Amnesty International]ORG … [ក្រុមហ៊ុន Chevron]ORG

## 8. Annotation procedure

- **Warm-up (done 4 Dec 2026).** Annotators who did not take part in the pilot labelled a separate 10-sentence warm-up document (31 names) before main labelling. Labels were compared with an answer key and common mistakes were posted to the team chat.
- **Only your own files.** Label the files listed for you in the assignment table. Labels are private per person, so double-labeled files stay independent.
- **Independent annotation.** Do not view or discuss another annotator's labels for the same document.
- **Facts are allowed; label advice is not.** You may translate a sentence or look up facts about a name (what it is, its full official name, what an acronym stands for). You may not ask a teammate or an AI tool which label or span to use. Do not read the source article (3.8).
- **Never leave a sentence blank.** Label the names you are sure of, make a best guess for the rest, and move on.
- **Segmentation errors.** Where a token boundary prevents a correct span, label as closely as possible and move on.
- **Questions** that block you can go to the shared team channel, so everyone gets the same answer.
- **Completion.** Mark each document as finished (✔) in INCEpTION and send a short "done" message at the end of each day.
- **Quality checks happen after export, not during labelling:** the label checker runs on all files, agreement is measured on the four double-labeled files (37–40), and the guideline lead curates the result (Section 9).
- **(v2.2) Curation.** After export, scripts listed candidate errors across all 40 files: strings labelled in one place but missed elsewhere, organization names with several span variants, organization type words never labelled, type-word and facility spans, checker errors, and all disagreements in files 37–40. The guideline lead decided each group in a curation workbook. A script then applied the decisions to a copy of the export and logged every change. Decisions that could not be applied mechanically were listed for manual review. The curated copy is dataset v1. A 20-row audit fixed 4 more spans (dataset v1.1), a rule-based audit of the whole corpus produced dataset v1.2, and a second random sample produced dataset v1.3, the curated version (Section 9).

## 9. Changes from v1, pilot and curation results

**Pilot.** Two annotators labeled the same 60 sentences independently. Span-level F1 was 0.64 (PER 0.86, LOC 0.58, ORG 0.51); token-level Cohen's κ was 0.76. Most disagreements fell into five patterns, each now covered by a rule:

| Pilot pattern | Disagreements | v2 change |
|---|---|---|
| Country or city: LOC or ORG? | 13 | Places are always LOC; label by type, not role (2, 5.1, 5.2) |
| Generic nouns, pronouns, roles | 13 | Expanded never-label list (6) |
| Name inside a larger phrase | 9 | Country/city names are LOC in any position, with two exceptions (5.1) |
| Long ORG names, acronyms, translations | 14 | Name + translation/acronym = two spans; descriptions excluded; "of X" rule (4.6–4.8) |
| Named body or generic word | 4 | Government, parliament, senate, councils (5.3) |
| Individual slips | 10 | Warm-up round; never leave a sentence blank (8) |

**Warm-up.** Four annotators labelled the 10-sentence warm-up. Span F1 against the answer key averaged 0.87 (range 0.80–0.97). PER was near-perfect; most errors were missed ORG names (party names, VOA, Khmer Rouge) and generic words labelled as names. The 4.7 exception (type word that is part of the real name) was added after the warm-up.

**(v2.2) Main set agreement (before curation, labelled under v2.1).** On the four double-labeled files (37–40), span-level F1 was 0.79 and token-level κ was 0.81 (F1 by label: PER 0.95, LOC 0.81, ORG 0.54). ORG remained the weakest label. Of the 62 disagreements involving ORG in the curation workbook, 32 were names only one annotator labelled, 28 were span-boundary differences (type words, descriptions, "of X") and 2 were LOC vs ORG; the v2.2 rules in 4.3, 4.7, 4.8 and 4.9 address the boundary cases.

**(v2.2) Curation.** The curation script made 784 span changes (583 added, 151 removed, 50 relabelled; a boundary change counts as one removal plus one addition). Ten open questions and fifteen manual-review rows were then decided by the guideline lead and applied in a follow-up round (29 change records). A final audit of 20 random changes and 6 unverified names found 4 more wrong spans, fixed in dataset v1.1 (6 change records). Label-checker errors fell from 132 (counted on the 44 annotator versions, so files 37–40 count twice) to 4 (on the 40 curated files); all 4 are known exceptions (punctuation glued to a token by the segmenter, one segmentation case, one span the curation kept on purpose). Validation found no issues in any of the 40 files.

**(v2.2) Dataset v1.3.** 2,000 sentences, 4,096 entities (PER 1,083, LOC 1,899, ORG 1,114). Split 80/10/10 by article, so every sentence of an article is in the same split: train 1,600 sentences (387 articles), dev 200 (47), test 200 (50). The split uses seed 44, the first seed for which each label's share in dev and test is within 5 percentage points of train (largest gap in v1.3: 2.2 points, dev ORG). v1.1, v1.2 and v1.3 keep the v1 split. v1.1 fixed 4 wrong spans found in a 20-row audit. v1.2 applies the v2.2 rules to the whole corpus: a rule-based audit led to 81 edits (182 change records), mostly ORG spans that should be split into body + country or reduced to the country. In a random sample of 30 v1.2 sentences, 1 span was wrong (since fixed). A second random sample of 50 test sentences found 8 wrong spans (missed names, a court split from its city, a description inside a name, a state name labelled ORG, a missing country-name word and a pagoda type word); v1.3 fixes them and the same patterns across the corpus (42 edits); New Delhi is labelled as the closest span (3.7), because the word segmenter joined its last letter to the next word.

**Note for the report:** the second pilot annotator was the project lead. Choosing "label by type" over v1's role test trades some semantic detail (a country acting as a government) for consistency across six annotators. **(v2.2)** The agreement figures above were measured under v2.1, before curation; dataset v1.3 follows v2.2.

## 10. Change log

| Date | Version | Change |
|---|---|---|
| 4 Dec 2026 | v2 | Released after the pilot (Section 9) |
| 5 Dec 2026 | v2 | 4.7 exception: type word that is part of the real name stays inside the span |
| 7 Dec 2026 | v2.1 | Wording only: export vs IOB2 (1), warm-up and facts-vs-labels (8), warm-up results (9) |
| 12 Dec 2026 | v2.2 | Curation decisions: role words before an organization (4.1); borders, armed forces and generic bodies + country (5.1); abbreviation dots and variants (3.2, 4.4); more location type words and exceptions (4.2); type word directly before a name vs description in between (4.3, 4.7); country splits (4.8); councils, courts and generic bodies (4.9); facilities, buildings and embassies (5.2); brands, Khmer Rouge tribunal, shortened party names, Islamic State, Palestinian Authority, កណ្ដាល (5.3); ក្រុមហ៊ុន before a company name always inside, ICC/Oxford/Unicef and media-word examples (4.7); never-label additions (6); curation procedure, main-set agreement and dataset v1.3 (8, 9); Central African Republic (4.2), Democratic Kampuchea (5.1), pagodas (5.2) |
