# INT4-квантование Llama 3.2 на Triton

В проекте сравнили, как размер группы при квантовании весов влияет на объём памяти, perplexity на WikiText-2 и скорость генерации на NVIDIA H200.

| Материал | PDF | Исходник LaTeX |
|---|---|---|
| Отчёт | [5 страниц](itmo-int4-report.pdf) | [itmo-int4-report.tex](itmo-int4-report.tex) |
| Презентация | [10 слайдов](itmo-int4-beamer.pdf) | [itmo-int4-beamer.tex](itmo-int4-beamer.tex) |

[Исходный код и инструкции по запуску](src/) · [Тесты](src/tests/) · [Результаты замеров на H200](src/results/h200/)

В папке `src` сохранена точная копия [homomorfism/itmo-final-project на момент коммита `b720e69`](https://github.com/homomorfism/itmo-final-project/tree/b720e6917cac3cb0ceb1f0585623451259aea4a9). Эту версию использовали для отчёта.
