# Rezultātu grafiku kopsavilkums

## Kā izmantot šos rezultātus

Pilnas atbildes precizitāte ir galvenais CAPTCHA atrisināšanas rādītājs, jo viena nepareiza rakstzīme padara visu CAPTCHA atbildi nepareizu. Rakstzīmju precizitāte un rakstzīmju kļūdu līmenis tiek izmantoti kā papildu rādītāji, jo tie parāda daļēju atpazīšanas kvalitātes zudumu un ļauj precīzāk raksturot kļūdu līknes.

Nozīmīgākie darba grafiki ir intensitātes līknes, jo tās parāda, kā katra atpazīšanas pieeja reaģē uz viena izolēta informācijas degradācijas faktora pieaugumu. Kļūdu intervāli attēlo 95% ticamības intervālus, kas aprēķināti ar butstrapa metodi attēlu līmenī, izmantojot 500 atkārtotas izlases. Robustuma AUC apkopo katru intensitātes līkni vienā rādītājā, kur 100% nozīmē nemainīgi perfektu atpazīšanu visā pārbaudītajā intensitāšu diapazonā.

## Ieteicamie attēli

- `overall_accuracy_comparison.png`: kopējs OCR un abu CNN variantu salīdzinājums.
- `clean_baseline_accuracy.png`: parāda, ka metodes spēj atrisināt kontrolēto tīro CAPTCHA uzdevumu pirms degradācijas piemērošanas.
- `grid_exact_match_accuracy_intensity_curves.png`: galvenais robustuma grafiks pilnas CAPTCHA atbildes precizitātei ar ticamības intervāliem.
- `grid_character_accuracy_intensity_curves.png`: papildu grafiks, kas parāda rakstzīmju līmeņa atpazīšanas saglabāšanos.
- `degradation_charts/`: atsevišķi, lielāki pilnas CAPTCHA atbildes precizitātes grafiki katram degradācijas tipam; tos ir vieglāk ievietot darba rezultātu sadaļā.
- `robustness_auc_exact_match_accuracy.png`: kompakts robustuma rādītājs katrai metodei un degradācijas grupai.
- `exact_accuracy_drop_by_degradation.png`: degradācijas ietekmes kopsavilkums katras degradācijas grupas ietvaros.
- `clean_to_worst_exact_accuracy_drop_by_degradation.png`: precizitātes kritums no tīra CAPTCHA attēla līdz sliktākajai intensitātei.
- `failure_modes_overall.png` un `top_confusions.md`: parāda dominējošos atpazīšanas kļūdu tipus.

## Kopējie rezultāti

| metode | attēlu skaits | pilnas atbildes precizitāte | rakstzīmju precizitāte | rakstzīmju kļūdu līmenis | vidējais rediģēšanas attālums |
| --- | --- | --- | --- | --- | --- |
| OCR (Tesseract LSTM) | 62000 | 47.86% | 72.22% | 31.00% | 2.1700 |
| CNN 1 (tīri dati) | 62000 | 18.56% | 35.09% | 64.98% | 4.5485 |
| CNN 2 (augmentēti dati) | 62000 | 75.79% | 87.10% | 12.95% | 0.9063 |

## Tīro attēlu bāzlīnija

| metode | pilnas atbildes precizitāte | rakstzīmju precizitāte | rakstzīmju kļūdu līmenis |
| --- | --- | --- | --- |
| OCR (Tesseract LSTM) | 87.60% | 98.57% | 2.11% |
| CNN 1 (tīri dati) | 97.70% | 99.66% | 0.36% |
| CNN 2 (augmentēti dati) | 98.80% | 99.83% | 0.19% |

## Vājākā vidējā degradācija katrai metodei

| metode | degradācija | pilnas atbildes precizitāte | rakstzīmju precizitāte | rakstzīmju kļūdu līmenis |
| --- | --- | --- | --- | --- |
| OCR (Tesseract LSTM) | Melna aizsegšana | 2.56% | 48.11% | 74.64% |
| CNN 1 (tīri dati) | Izšķirtspējas samazināšana | 0.00% | 4.81% | 95.20% |
| CNN 2 (augmentēti dati) | Dilatācija | 39.90% | 66.18% | 33.87% |

## Lielākais kritums no degradācijas grupas bāzlīmeņa

| metode | degradācija | bāzes intensitāte | sliktākā intensitāte | pilnas atbildes kritums, proc. punkti | rakstzīmju precizitātes kritums, proc. punkti |
| --- | --- | --- | --- | --- | --- |
| OCR (Tesseract LSTM) | Fona troksnis | 0 | 10 | 87.60 | 98.57 |
| CNN 1 (tīri dati) | Aizmiglojums | 0 | 3 | 97.70 | 96.84 |
| CNN 2 (augmentēti dati) | Aizmiglojums | 0 | 3 | 98.80 | 93.41 |

## Lielākais kritums no tīra attēla

| metode | degradācija | sliktākā intensitāte | kritums pret tīru attēlu, proc. punkti | rakstzīmju kritums pret tīru attēlu, proc. punkti |
| --- | --- | --- | --- | --- |
| OCR (Tesseract LSTM) | Sliekšņošanas kļūda | 40 | 87.60 | 98.23 |
| CNN 1 (tīri dati) | Aizmiglojums | 3 | 97.70 | 96.84 |
| CNN 2 (augmentēti dati) | Aizmiglojums | 3 | 98.80 | 93.41 |

## Labākais pilnas atbildes robustuma AUC katrai degradācijai

| degradācija | metode | robustuma AUC (%) | bāzes vērtība | sliktākā vērtība | sliktākā intensitāte |
| --- | --- | --- | --- | --- | --- |
| Aizmiglojums | OCR (Tesseract LSTM) | 79.85% | 87.60% | 45.30% | 3 |
| Izšķirtspējas samazināšana | CNN 2 (augmentēti dati) | 90.50% | 98.80% | 0.20% | 25 |
| Pikseļu zudums | CNN 2 (augmentēti dati) | 96.81% | 98.80% | 88.70% | 40 |
| Sliekšņošanas kļūda | CNN 2 (augmentēti dati) | 56.73% | 97.70% | 0.00% | 30 |
| Fona troksnis | CNN 2 (augmentēti dati) | 60.87% | 98.80% | 0.00% | 20 |
| Pilna attēla troksnis | CNN 2 (augmentēti dati) | 96.17% | 98.80% | 85.20% | 20 |
| Balta aizsegšana | CNN 2 (augmentēti dati) | 97.92% | 98.80% | 97.00% | 30 |
| Melna aizsegšana | CNN 2 (augmentēti dati) | 41.79% | 98.80% | 0.00% | 30 |
| Erozija | CNN 2 (augmentēti dati) | 93.70% | 98.80% | 85.20% | 2 |
| Dilatācija | OCR (Tesseract LSTM) | 70.80% | 87.60% | 33.40% | 3 |

## Augmentētā CNN vidējā pilnas atbildes precizitātes priekšrocība

Pozitīvas vērtības nozīmē, ka augmentētais CNN konkrētajā degradācijas grupā ir precīzāks.

### Salīdzinājumā ar tikai tīriem attēliem apmācītu CNN

| degradācija | salīdzināmā metode | bāzes metode | starpība, proc. punkti |
| --- | --- | --- | --- |
| Pilna attēla troksnis | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +95.83 |
| Erozija | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +93.47 |
| Balta aizsegšana | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +83.38 |
| Pikseļu zudums | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +83.23 |
| Izšķirtspējas samazināšana | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +71.70 |
| Fona troksnis | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +65.18 |
| Aizmiglojums | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +63.32 |
| Sliekšņošanas kļūda | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +44.59 |
| Melna aizsegšana | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +40.10 |
| Dilatācija | CNN 2 (augmentēti dati) | CNN 1 (tīri dati) | +39.63 |

### Salīdzinājumā ar OCR

| degradācija | salīdzināmā metode | bāzes metode | starpība, proc. punkti |
| --- | --- | --- | --- |
| Erozija | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +74.23 |
| Pilna attēla troksnis | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +68.55 |
| Balta aizsegšana | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +51.16 |
| Pikseļu zudums | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +50.57 |
| Fona troksnis | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +47.52 |
| Melna aizsegšana | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +37.60 |
| Dilatācija | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | -21.87 |
| Aizmiglojums | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | -12.50 |
| Sliekšņošanas kļūda | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | +12.02 |
| Izšķirtspējas samazināšana | CNN 2 (augmentēti dati) | OCR (Tesseract LSTM) | -8.83 |

## Biežākās kļūdu rindas

| metode | degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- | --- |
| OCR (Tesseract LSTM) | Melna aizsegšana | 10 | <INS> | i | Ievietošana | 687 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 20 | <INS> | I | Ievietošana | 638 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 10 | <INS> | I | Ievietošana | 459 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 30 | <INS> | I | Ievietošana | 431 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 15 | <INS> | I | Ievietošana | 430 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 15 | <INS> | i | Ievietošana | 401 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 5 | <INS> | i | Ievietošana | 380 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 20 | <INS> | i | Ievietošana | 308 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 30 | <INS> | A | Ievietošana | 259 |
| OCR (Tesseract LSTM) | Melna aizsegšana | 5 | <INS> | I | Ievietošana | 175 |
| OCR (Tesseract LSTM) | Fona troksnis | 10 | W | <DEL> | Dzēšana | 161 |
| OCR (Tesseract LSTM) | Pilna attēla troksnis | 15 | W | <DEL> | Dzēšana | 161 |
| OCR (Tesseract LSTM) | Fona troksnis | 10 | M | <DEL> | Dzēšana | 160 |
| OCR (Tesseract LSTM) | Pilna attēla troksnis | 20 | M | <DEL> | Dzēšana | 160 |
| CNN 1 (tīri dati) | Aizmiglojums | 3 | M | W | Aizvietošana | 160 |

## Piezīmes rezultātu aprakstam

- Vispirms apraksti tīro attēlu bāzlīniju, pēc tam analizē robustumu izolētās degradācijas grupās.
- Katrai degradācijas grupai raksturo līknes formu: pakāpenisks kritums, straujš sabrukums vai nemonotona uzvedība.
- Robustuma AUC izmanto gadījumos, kad vienai metodei vienā degradācijas grupā nepieciešams viens apkopojošs skaitlis.
- Pilnas atbildes precizitāti interpretē kā stingro gala rādītāju, bet rakstzīmju precizitāti un rakstzīmju kļūdu līmeni izmanto kā diagnostiskus rādītājus.
- Dzēšanas kļūdu pārsvars norāda uz rakstzīmju informācijas zudumu, savukārt ievietošanas kļūdu pārsvars norāda, ka troksnis vai fona elementi tiek interpretēti kā rakstzīmes.
- Augmentētais CNN jāanalizē atsevišķi no tikai tīriem attēliem apmācītā CNN, jo tas atbild uz citu jautājumu: vai sintētisku degradāciju iekļaušana apmācībā uzlabo robustumu.
