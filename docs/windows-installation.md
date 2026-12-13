# Open Audio Restore Studio no Windows

[Português](#instalar) · [English](#install-on-windows) · [简体中文](#在-windows-上安装)

## Instalar

1. Abra [GitHub Releases](https://github.com/theobarros22/open-audio-restore/releases) e baixe o instalador `windows-x64-setup.exe` da versão desejada e seu `SHA256SUMS.txt`.
2. No PowerShell, execute `Get-FileHash -Algorithm SHA256 -LiteralPath <caminho-do-instalador>` e compare o hash com o arquivo publicado.
3. Execute o instalador e abra **Open Audio Restore** pelo menu Iniciar. O pacote é instalado para o usuário atual e inclui Python e Tcl/Tk.
4. No Studio, use o seletor **Idioma / Language / 语言** para alternar entre **Português**, **English** e **简体中文**. O assistente do instalador tem versões em português e inglês.

Esta edição é beta e o instalador não tem assinatura Authenticode. O processamento principal do Studio roda localmente. FFmpeg, bibliotecas de IA opcionais e pesos dos modelos são distribuídos separadamente. Para remover o Studio, use **Aplicativos instalados** nas Configurações do Windows.

## Gerar o instalador

Na raiz do repositório, use Windows x64 com Python 3.13 x64, PyInstaller 6.21.0 e Inno Setup 6.7.3. Ajuste o caminho do compilador para a instalação local.

```powershell
py -3.13 -m pip install 'PyInstaller==6.21.0' 'numpy>=2.0,<3'
powershell -NoProfile -File packaging/windows/build.ps1 `
    -Version 0.2.0-beta.1 `
    -OutputDir test-output/windows-release `
    -InnoCompiler "$env:LOCALAPPDATA/Programs/Inno Setup 6/ISCC.exe"
```

O script empacota `studio.py`, inclui as licenças do runtime e grava o instalador e `SHA256SUMS.txt` no diretório de saída. Use a tag correspondente à versão que pretende gerar. Os binários são anexados à release do GitHub.

Para validar antes de publicar, instale em um diretório de teste, abra o Studio e alterne entre os três idiomas. Confira os rótulos nos botões e painéis, desinstale o aplicativo e compare o SHA-256 com o arquivo que vai ser anexado à release.

## Install on Windows

1. Download the `windows-x64-setup.exe` installer and its `SHA256SUMS.txt` from [GitHub Releases](https://github.com/theobarros22/open-audio-restore/releases).
2. In PowerShell, run `Get-FileHash -Algorithm SHA256 -LiteralPath <installer-path>` and compare the result with the published checksum.
3. Run the installer and start **Open Audio Restore** from the Start menu. The package installs for your Windows user and includes Python and Tcl/Tk.
4. Open **Idioma / Language / 语言** in Studio to switch between **Português**, **English**, and **简体中文**. The setup wizard supports English and Brazilian Portuguese.

The beta installer is unsigned. Studio's core processing runs locally. FFmpeg, optional AI runtimes, and model weights are distributed separately. To uninstall, open **Installed apps** in Windows Settings.

To build the installer, follow [the PowerShell commands above](#gerar-o-instalador) on Windows x64 with Python 3.13 x64, PyInstaller 6.21.0, and Inno Setup 6.7.3.

## 在 Windows 上安装

1. 在 [GitHub 发布页](https://github.com/theobarros22/open-audio-restore/releases) 下载 `windows-x64-setup.exe` 安装程序和对应的 `SHA256SUMS.txt`。
2. 在 PowerShell 中运行 `Get-FileHash -Algorithm SHA256 -LiteralPath <安装程序路径>`，并与发布的校验值比较。
3. 运行安装程序，然后从「开始」菜单打开 **Open Audio Restore**。安装面向当前 Windows 用户，包含 Python 和 Tcl/Tk。
4. 在 Studio 中使用 **Idioma / Language / 语言** 切换 **Português**、**English** 和 **简体中文**。安装向导提供英语和巴西葡萄牙语。

此测试版安装程序未签名。Studio 的核心音频处理在本地运行。FFmpeg、可选的 AI 运行库和模型权重单独分发。若需卸载，请打开 Windows 设置中的「已安装的应用」。

如需构建安装程序，请在 Windows x64 上使用 Python 3.13 x64、PyInstaller 6.21.0 和 Inno Setup 6.7.3，并运行[上面的 PowerShell 命令](#gerar-o-instalador)。
