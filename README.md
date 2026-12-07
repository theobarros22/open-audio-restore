# open-audio-restore

Execute na raiz do repositório. Use o Python existente e, para os PNGs, o FFmpeg já presente no PATH.

```powershell
rtk proxy python audio.py spectrum entrada.wav espectrogramas
rtk proxy python audio.py split entrada.wav canais
rtk proxy python audio.py denoise entrada.wav limpa.wav --profile-start 0.1 --profile-end 0.8 --db 12
rtk proxy python test_audio.py
```

A entrada é WAV PCM de 16 bits, mono ou estéreo. Split exige estéreo e salva L.wav e R.wav sem recodificar as amostras. Spectrum salva um PNG com legenda para cada canal. Denoise usa um intervalo de somente ruído (em segundos) no próprio arquivo e calcula um perfil por canal. A redução usa FFT de 2048, janela Hann, salto 512 e reconstrução com sobreposição normalizada. A saída mantém taxa, canais, contagem de amostras e formato PCM, sem sobrescrever arquivos. Os WAVs processados são carregados na memória. PNG é uma visualização estática. Os testes usam tons e ruído estacionário sintético.

## Contribuições

Contribuições são bem-vindas via issues e pull requests. Descreva o caso de uso e rode o teste WAV antes de enviar mudanças. Use arquivos sintéticos ou amostras que você tenha autorização para compartilhar.

## Licença

MIT. Preserve o aviso de copyright e a licença ao redistribuir o código.
