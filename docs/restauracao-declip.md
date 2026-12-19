# Restauração antes da mixagem: polaridade, declip e relatório de qualidade

Por que existe: no teste real do show **SHOW CAMPO SB** (14/12/2026) todas as versões
tratadas foram reprovadas na escuta. Medidas depois (`master.py check`), todas tinham
os mesmos defeitos:

| Medida (trecho 68m10, 60 s) | Mesa bruta | Versões reprovadas (C, D, G, H, A/B) |
|---|---|---|
| Polaridade | **canal R invertido** (correlação −0,999) | corrigida |
| Amostras clipadas | **6,5 % (L) / 5,4 % (R)**, trechos de até 115 amostras | 0 % |
| LRA (faixa de loudness) | 15,4 LU | **1,4 a 3,5 LU** (dinâmica esmagada) |
| Energia < 120 Hz vs fonte | — | **+12 a +17 dB** (grave embolado) |

A mesa é um mono enviado aos dois canais do gravador com um deles invertido: em
mono (celular, TV) a música quase some. E o declip antigo (spline cúbica dos scripts
v3–v6) também reescrevia os picos mais altos de cada janela de 0,5 s **mesmo sem
clipagem**.

## O que entrou no motor

* `oar/restoration/declip.py`: reconstrução por interpolação AR com restrição de
  clipagem (Janssen 1986; Abel & Smith 1991). Só mexe nas amostras clipadas; em áudio
  sem clipagem a saída é **bit a bit igual** à entrada. Detecta só topos planos (clip
  digital), não o topo redondo de uma onda alta.
* `oar/restoration/stereo.py` + `run.py`: detecta par mono invertido, soma em mono e,
  onde **só um canal clipou, usa o outro canal** (no show isso recupera 1,1 % das
  amostras sem nenhuma estimativa). O declip roda uma vez só no mono.
* `oar/quality.py` + `master.py check`: relatório objetivo (LUFS, LRA, true peak,
  % clipado, correlação, energia por banda) com regras que dão erro para
  sobrecompressão, grave embolado, clipagem, polaridade, true peak e agudo perdido.
  Roda as 10 versões reprovadas: **todas** dão erro de sobrecompressão e grave embolado.
* `oar/mastering/eq.py`: EQ estático de fase linear (sem atraso, sem borrar fase), com o preset
  `show-presenca` (+4 dB em 3 kHz, +5 dB acima de 7 kHz, −2 dB abaixo de 180 Hz, HP 40 Hz),
  escolhido na escuta do show ("melhor o J").

```
python master.py restore mesa.wav mesa-restaurada.wav
python master.py process mesa-restaurada.wav master.wav --eq show-presenca --target -14 --ceiling -1 --bits 24
python master.py check master.wav --source mesa.wav
```

## Prova com gabarito (`python -m benchmarks.declip arquivo.wav`)

Clipamos um áudio limpo, reconstruímos e medimos SDR (dB) contra o original. Maior é
melhor. "v6" é a spline cúbica dos scripts do show, portada fielmente.

Áudio da câmera OSMO no show (música, 20 s, 44,1 kHz):

| clipado | sem reparo | v6 | **novo** | ganho do novo |
|---|---|---|---|---|
| 0 % | ∞ | 40,3 (estraga) | **∞ (intacto)** | — |
| 1 % | 29,2 | 27,8 | **36,8** | +7,6 |
| 3 % | 21,4 | 23,2 | **28,5** | +7,1 |
| 6,5 % | 16,2 | 19,9 | **24,3** | +8,1 |
| 10 % | 13,6 | 17,5 | **21,6** | +8,0 |

Voz isolada da OSMO (20 s, inclui silêncios, então o mesmo % de clipagem é muito
mais severo):

| clipado | sem reparo | v6 | **novo** |
|---|---|---|---|
| 1 % | 11,7 | 18,7 | **22,0** |
| 3 % | 6,9 | 10,9 | **13,4** |
| 6,5 % | 2,7 | 2,7 | **8,0** |
| 10 % | 0,2 | 0,2 | 0,2 (trechos > 600 amostras ficam como estão) |

O espectro reconstruído bate com o original em ±0,5 dB por banda; o clipado tinha
+5 dB de grave e +2,4 dB de brilho falsos (distorção).

Velocidade: RTF 0,02 a 0,18 por canal (1 % a 10 % clipado). O trecho real de 60 s da
mesa (mono invertido, 5,4 % clipado nos dois canais) levou 10,6 s (RTF 0,18), ou seja,
cerca de 14 min para o show de 75 min.

## Escuta real (19/12)

* PROVA_1 a 4 (com gabarito): Theo ouviu o declip novo mais perto do original que o v6.
* Trecho real da mesa: Theo preferiu o v6 (K) ao novo (I). Medido: o I tinha 1,5 dB a
  mais abaixo de 80 Hz e picos reconstruídos maiores (mediana 1,24x contra 1,06x o
  nível de clip). O teto da reconstrução caiu de +12 dB para +6 dB (`max_gain` 2,0),
  o que também melhora o gabarito (24,3 para 24,6 dB) e reduz a diferença de grave
  para 0,6 dB. Teste cego com timbre igualado em andamento.

## Limites conhecidos

* Trechos clipados acima de 600 amostras (13,6 ms a 44,1 kHz) não são reconstruídos.
* A detecção espera clipagem digital (topo plano). Para clipagem que passou por MP3/AAC
  ou por equipamento analógico, aumente `DeclipSettings.flat_tolerance` (ex.: 0,01)
  e baixe `--threshold`.
* O relatório compara timbre com a fonte só se a fonte não estiver clipada, porque os
  agudos de uma fonte clipada são em parte distorção.
* Reconstruir o pico não devolve instrumentos que a mesa não captou: a mesa do show é
  quase só voz. Isso é limite da fonte, não do motor.
