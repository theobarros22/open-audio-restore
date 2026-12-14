"""Short interface labels for the Studio's three language options."""

LANGUAGES = ("Português", "English", "简体中文")

_MESSAGES = {
    "Idioma": ("Language", "语言"),
    "Abrir WAV": ("Open WAV", "打开 WAV"),
    "Abrir áudio": ("Open audio", "打开音频"),
    "Áudio": ("Audio", "音频"),
    "Convertendo para WAV de trabalho…": ("Converting to a working WAV…", "正在转换为工作 WAV…"),
    "Original preservado; editando cópia PCM 24 bits de {fmt}: {name}": (
        "Original kept; editing a 24-bit PCM copy of {fmt}: {name}",
        "原文件保持不变；正在编辑 {fmt} 的 24 位 PCM 副本：{name}"),
    "Abrir projeto": ("Open project", "打开项目"),
    "Salvar projeto": ("Save project", "保存项目"),
    "Exportar MP4": ("Export MP4", "导出 MP4"),
    "Escolher vídeo MP4": ("Choose MP4 video", "选择 MP4 视频"),
    "Escolher WAV final sincronizado": ("Choose an aligned final WAV", "选择已对齐的最终 WAV"),
    "Preparando exportação MP4…": ("Preparing MP4 export…", "正在准备导出 MP4…"),
    "Conferindo a sincronia entre o vídeo e o WAV…": (
        "Checking video and WAV alignment…", "正在检查视频与 WAV 的对齐…"),
    "Codificando AAC e conferindo o pico real…": (
        "Encoding AAC and checking true peak…", "正在编码 AAC 并检查真峰值…"),
    "Copiando a imagem e montando o MP4…": (
        "Copying the picture track and muxing MP4…", "正在复制视频轨并封装 MP4…"),
    "Conferindo a imagem e a sincronia do MP4…": (
        "Verifying MP4 picture and audio alignment…", "正在验证 MP4 画面和音频同步…"),
    "Vídeo base sem áudio de referência": ("Source video has no reference audio", "源视频没有参考音轨"),
    "Vídeo base → WAV: {lag:.2f} ms": ("Source video → WAV: {lag:.2f} ms", "源视频 → WAV：{lag:.2f} 毫秒"),
    "MP4 exportado: {name} · {frames} quadros preservados · WAV → MP4: {lag:.2f} ms em {windows} janelas · {lufs:.1f} LUFS / {peak:.1f} dBTP": (
        "MP4 exported: {name} · {frames} frames preserved · WAV → MP4: {lag:.2f} ms in {windows} windows · {lufs:.1f} LUFS / {peak:.1f} dBTP",
        "已导出 MP4：{name} · 保留 {frames} 帧 · WAV → MP4：{windows} 个窗口内 {lag:.2f} 毫秒 · {lufs:.1f} LUFS / {peak:.1f} dBTP"),
    "Exportar WAV": ("Export WAV", "导出 WAV"),
    "Salvar WAV": ("Save WAV", "保存 WAV"),
    "Desfazer": ("Undo", "撤销"),
    "Refazer": ("Redo", "重做"),
    "Nenhum áudio aberto": ("No audio open", "未打开音频"),
    "Abra um áudio ou retome um projeto salvo.": (
        "Open audio or resume a saved project.", "打开音频文件或继续已保存的项目。"),
    "Espectrograma": ("Spectrogram", "频谱图"),
    "Waveform": ("Waveform", "波形"),
    "Paleta": ("Palette", "配色"),
    "Visão geral": ("Overview", "概览"),
    "Zoom −": ("Zoom −", "缩小"),
    "Zoom +": ("Zoom +", "放大"),
    "Zoom na seleção": ("Zoom to selection", "缩放至选区"),
    "Ver tudo": ("Fit all", "显示全部"),
    "‹ Pan": ("‹ Pan", "‹ 左移"),
    "Pan ›": ("Pan ›", "右移 ›"),
    "V −": ("V −", "纵向 −"),
    "V +": ("V +", "纵向 +"),
    "V 1×": ("V 1×", "纵向 1×"),
    "Tratamento": ("Processing", "处理"),
    "Regiões": ("Regions", "区域"),
    "Marcadores": ("Markers", "标记"),
    "Seleção": ("Selection", "选区"),
    "Início (s)": ("Start (s)", "起点（秒）"),
    "Fim (s)": ("End (s)", "终点（秒）"),
    "Voz IA (local)": ("AI voice (local)", "AI 人声（本地）"),
    "Limite (dB)": ("Limit (dB)", "上限（dB）"),
    "Mistura (%)": ("Mix (%)", "混合（%）"),
    "Melhorar voz": ("Enhance voice", "增强人声"),
    "Redução por perfil": ("Noise profile", "噪声配置"),
    "Redução (dB)": ("Reduction (dB)", "降噪量（dB）"),
    "Reduzir ruído": ("Reduce noise", "降噪"),
    "Cancelar": ("Cancel", "取消"),
    "Máscara espectral": ("Spectral mask", "频谱遮罩"),
    "Mín. (Hz)": ("Min (Hz)", "最低（Hz）"),
    "Máx. (Hz)": ("Max (Hz)", "最高（Hz）"),
    "Ganho (dB)": ("Gain (dB)", "增益（dB）"),
    "Aplicar máscara": ("Apply mask", "应用遮罩"),
    "Trechos salvos": ("Saved regions", "已保存的区域"),
    "Criar região": ("Create region", "创建区域"),
    "Selecionar": ("Select", "选择"),
    "Ouvir região": ("Play region", "播放区域"),
    "Exportar região": ("Export region", "导出区域"),
    "Exportar": ("Export", "导出"),
    "Renomear": ("Rename", "重命名"),
    "Excluir": ("Delete", "删除"),
    "Renomear região": ("Rename region", "重命名区域"),
    "Novo nome da região:": ("New region name:", "区域新名称："),
    "Renomear marcador": ("Rename marker", "重命名标记"),
    "Nome:": ("Name:", "名称："),
    "Pontos na linha do tempo": ("Timeline markers", "时间轴标记"),
    "Marcar cursor": ("Mark cursor", "在光标处标记"),
    "Ir ao ponto": ("Go to marker", "跳转至标记"),
    "Ouvir antes": ("Play original", "播放原始音频"),
    "Ouvir depois": ("Play processed", "播放处理后音频"),
    "Ouvir resíduo": ("Play residual", "播放残差"),
    "Parar": ("Stop", "停止"),
    "Loop": ("Loop", "循环播放"),
    "Forma de onda (min/max)": ("Waveform (min/max)", "波形（最小/最大值）"),
    "Frequência": ("Frequency", "频率"),
    "Projeto OAR": ("OAR project", "OAR 项目"),
    "Religar WAV original do projeto": ("Relink original project WAV", "重新链接项目的原始 WAV"),
    "Abra um WAV PCM de 16 bits.": ("Open a 16-bit PCM WAV.", "请打开 16 位 PCM WAV 文件。"),
    "Arraste no gráfico um trecho com apenas ruído.": (
        "Drag across a section that contains only noise.", "在图中拖动以选中仅含噪声的片段。"),
    "Selecione um trecho antes de dar zoom na seleção.": (
        "Select a section before zooming in.", "请先选择片段，再缩放至选区。"),
    "Selecione um trecho antes de criar uma região.": (
        "Select a section before creating a region.", "请先选择片段，再创建区域。"),
    "Selecione um intervalo de ruído válido.": ("Select a valid noise interval.", "请选择有效的噪声区间。"),
    "Selecione um intervalo de tempo válido para a máscara.": (
        "Select a valid time interval for the mask.", "请选择遮罩的有效时间区间。"),
    "Processamento cancelado.": ("Processing canceled.", "处理已取消。"),
    "Falha ao processar o WAV.": ("Could not process the WAV.", "无法处理此 WAV 文件。"),
    "Cancelando…": ("Canceling…", "正在取消…"),
    "Verificando projeto…": ("Checking project…", "正在检查项目…"),
    "Abertura de projeto cancelada.": ("Opening the project was canceled.", "已取消打开项目。"),
    "Seleção alterada; prévia descartada.": ("The selection changed. Preview discarded.", "选区已更改，预览已丢弃。"),
    "Aguarde a verificação SHA-256 do WAV antes de salvar o projeto.": (
        "Wait for the WAV hash check before saving the project.", "请等待 WAV 的哈希校验完成后再保存项目。"),
}


def translate(language, label):
    if language == "English" and label in _MESSAGES:
        return _MESSAGES[label][0]
    if language == "简体中文" and label in _MESSAGES:
        return _MESSAGES[label][1]
    return "Forma de onda" if label == "Waveform" else label
