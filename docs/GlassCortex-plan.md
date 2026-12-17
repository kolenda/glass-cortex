# GlassCortex
## Plan pierwszego wydania • 17 grudnia 2026

**Cel demonstracji** — w minutę odwiedzający porównuje dwa zdania, widzi różnicę w modelu 3D i potrafi wskazać liczby oraz tokeny, które ją opisują. Wszystko działa w karcie przeglądarki. Użytkownik końcowy nie instaluje narzędzi, a jego tekst pozostaje na urządzeniu.

**Pierwszy kadr** — dwa edytowalne zdania nad widokiem pięciu bloków. Na końcu obu zdań wybrana jest kropka. Zaznaczenie głowy otwiera inspektor z dwiema seriami wag i różnicą. Kliknięcie elementu pokazuje token źródłowy, jego pozycję, wartości A i B oraz precyzyjny etap obliczeń. Przycisk Reset przywraca przykład.

## Eksperyment otwierający

- A — Once upon a time there was a little dog.
- B — Once upon a time there was a little cat.

W referencyjnym uruchomieniu oba wejścia mają po 12 tokenów z BOS. Tokenizer dzieli końcówki na „ do” + „g” oraz „ c” + „at”. Dla obu wejść wygrywa token 291 („ The” z początkową spacją). W ostatniej warstwie, głowie o indeksie 2, dla zapytania z pozycji 11 waga attention na pozycji 10 wynosi odpowiednio 0,768591464 i 0,635601521. Różnica B − A to −0,132989943. To udział w rozkładzie attention konkretnej głowy. Wpływ przyczynowy na wynik wymaga osobnego eksperymentu.

W kodzie i interfejsie indeksujemy od zera, łącznie z pozycją BOS. Widoczne etykiety L4, H2 i token 11 odpowiadają indeksom w plikach. W wynikach pokazujemy spacje i granice fragmentów tekstu.

## Plan realizacji

| Etap | Zakres | Kryterium odbioru |
| --- | --- | --- |
| GC.0 • gotowe w starterze | Natywny wzorzec llama2.c, pliki modelu z kontrolą SHA-256, testy C++ i Python. | Świeży build przechodzi 3 testy CTest. Wzorzec zapisany w tests/golden.json. |
| GC.1 • pierwsze zlecenie | Silnik w WebAssembly w Web Workerze. Edytowalne A/B, tokeny, top 5, wykres dla ostatniej pozycji i wybór głowy ostatniej warstwy. React, TypeScript, Vite. | Przeglądarka przelicza zmienione zdanie. Oba przykłady zgadzają się z wzorcem. Wynik powtarzalny po zamianie promptów i resecie. |
| GC.2 • pierwszy widok 3D | Three.js, WebGL 2, pięć bloków po osiem głów, wybór warstwy i głowy, orbit, zoom, focus, reset. Hook po softmaxie w każdej warstwie. | Kliknięcie dowolnej głowy pokazuje rzeczywisty wiersz attention i wyróżnia tokeny. Widać, co zmieniło się po zamianie A z B. |
| GC.3 • inspekcja na żądanie | Wybór pozycji, Q i K po RoPE, V, MLP po SwiGLU, wyjście bloku. Ponowne obliczenia tylko przy braku danych. | Po wybraniu L4/H2/11 wracają wyniki eksperymentu. Powrót do zapisanego widoku nie wykonuje kolejnej inferencji. Szybki ruch kamery nie podmienia bieżącego wyniku starym. |
| GC.4 • wydanie portfolio | Wyrównanie tokenów dla różnych długości, legenda, dwa dodatkowe przykłady, dokumentacja po angielsku, test statycznego buildu w podkatalogu. | W świeżym profilu Chrome i Firefox działa wejście, wybór, porównanie i reset. Brak ruchu sieciowego z treścią promptów. Paczka dist gotowa do publikacji. |

**Poza pierwszym wydaniem** — trening, edycja wag, interwencje, kwantyzacja, kolejne modele, konta i backend. Na początek wystarczy przewidywanie jednego następnego tokenu. Generowanie wielu tokenów dodać później jako osobną oś czasu.

## Decyzje techniczne

1. **Silnik.** Stories260K FP32 ma 5 warstw, dim 64, FFN 172, 8 głów zapytań i 4 głowy KV, po 8 składowych. Słownik i maksymalny kontekst mają po 512 pozycji. Głowa zapytania h używa głowy KV floor(h/2). Referencyjny run.c zostaje bez zmian. Port i warstwę ABI trzymamy osobno. Zachować informacje o licencji przy adaptacji kodu.
2. **Praca w tle.** Jeden Worker, jeden egzemplarz wag. A i B można liczyć sekwencyjnie z resetem stanu. Kopiować wyniki z pamięci WASM przed kolejnym przebiegiem. Do UI wysyłać tylko własne bufory. Nie przekazywać pamięci modułu jako transferable. Na start bez pthreads i SharedArrayBuffer.
3. **Kontrakt.** Żądanie zawiera requestId, runId, stage, layer, head i position. RunId jednoznacznie identyfikuje model, wersję instrumentacji i całą sekwencję ID. Odpowiedź powtarza identyfikatory i niesie shape, typ, wartości oraz czas pomiaru. Sprawdzać zakresy przed wejściem do WASM. Obsłużyć zbyt długi tekst przed zapisaniem do bufora.
4. **Kamera.** Widok ogólny pokazuje np. entropię attention na ostatniej pozycji. Zbliżenie odsłania głowy i ich rozkłady. Po ustabilizowaniu widoku przez około 150 ms wyślij najwyżej jedno nowe żądanie. Kliknięcie przypina wybór. Starsze wyniki nie mogą nadpisać nowszych. Przy zmianie poziomu użyj histerezy. Pamięć podręczna LRU z limitem bajtów. Przy tak małym modelu najpierw zmierzyć pełne ponowne wykonanie, potem rozważyć checkpointy.
5. **Porównanie.** B − A, wspólna skala i legenda z zerem pośrodku. Pokazać liczby również w inspektorze. Dla wektorów zerowych cosinus jest nieokreślony. Do GC.4 porównywać po indeksie tylko po potwierdzeniu zgodności pozycji lub dla znanego przykładu. Zawsze dostępne niezależne wyniki A i B. Potem wyrównanie sekwencji tokenów z oznaczonymi lukami i ręcznym wyborem pozycji. Brakująca wartość pozostaje pusta.
6. **Widok.** Czytelna kompozycja pięciu równoległych przekrojów, jasne podpisy, kolor dla danych, ograniczona liczba połączeń po zaznaczeniu. Oś czasu pokazuje wybraną pozycję wejścia. Ekran ma działać na laptopie 1366 × 768. W razie braku WebGL pozostaje inspektor 2D.
7. **Rzetelność.** Animacja prezentuje zapisane obliczenia. Przy każdej wartości podać źródło, etap i jednostkę. Dołączyć informację, że model uzupełnia proste opowiadania angielskie. Wagi attention nie są miarą pewności odpowiedzi ani pełnym objaśnieniem rozumowania.

## Testy i pomiary

- Utrzymywać natywny wzorzec poza ścieżką produkcyjną. Zmiana wzorca wymaga opisania przyczyny. Dla FP32 zacząć od |wynik − wzorzec| ≤ 1e−4 + 1e−4 × |wzorzec|. Raportować największy błąd i indeks. Sprawdzić identyczne ID tokenów, top-1 i sumy wierszy attention w tolerancji 1e−5.
- Sprawdzić A=A, A/B i B/A, ponowne A po B, różne długości, pusty tekst, Unicode, przekroczenie limitu, uszkodzony plik i spóźnioną odpowiedź Workera. Dla wspólnego prefiksu wyniki wcześniejszych pozycji pozostają takie same. Porównać logits przy włączonym i wyłączonym hooku.
- W wersji produkcyjnej zmierzyć oddzielnie start, inferencję A/B, kopiowanie i rendering. Podać sprzęt, przeglądarkę, liczbę tokenów, medianę i p95 z 30 ciepłych prób. Cel roboczy po GC.3 to płynny obrót przy 60 Hz na komputerze autora. Optymalizować na podstawie pomiarów.
- Po każdym etapie podać komendę uruchomienia, wyniki, ograniczenia i krótką próbę manualną. Następną decyzję podejmujemy po działającym demie.

## Źródła i pliki

- [Stories260K i tokenizer](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) oraz [konfiguracja treningu](https://huggingface.co/karpathy/tinyllamas/blob/main/stories260K/readme.md).
- [llama2.c](https://github.com/karpathy/llama2.c) i lokalny katalog third_party/llama2.c z licencją.
- README.md zawiera instrukcję testów. CODEX_START.md zawiera gotowe zlecenie GC.1.
