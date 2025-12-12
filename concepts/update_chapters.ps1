# Script to update chapters 12-19 with consistent header format

$chapters = @(
    @{num=12; title="Custom Models and Training with TensorFlow"; subtitle="TensorFlow Graphs, Custom Loss Functions, and AutoGraph"; color1="#FF6B9D"; color2="#C44569"},
    @{num=13; title="Loading and Preprocessing Data"; subtitle="Data Pipelines, Prefetching, and TFRecord Format"; color1="#4FACFE"; color2="#00F2FE"},
    @{num=14; title="Deep Computer Vision Using CNNs"; subtitle="Convolutional Layers, Pooling, and CNN Architectures"; color1="#FA709A"; color2="#FEE140"},
    @{num=15; title="Processing Sequences Using RNNs and CNNs"; subtitle="Recurrent Neurons, LSTM, GRU, and 1D Convolutions"; color1="#30CDC8"; color2="#2EBAC6"},
    @{num=16; title="Natural Language Processing with Attention"; subtitle="Encoder-Decoder, Attention Mechanisms, and Transformers"; color1="#A8EDEA"; color2="#FED6E3"},
    @{num=17; title="Autoencoders and GANs"; subtitle="Representation Learning and Generative Models"; color1="#FF9A8B"; color2="#FF6A88"},
    @{num=18; title="Reinforcement Learning"; subtitle="MDPs, Q-Learning, DQN, and Policy Gradients"; color1="#4FACFE"; color2="#00F2FE"},
    @{num=19; title="Training and Deploying at Scale"; subtitle="TensorFlow Serving, TFLite, and Distributed Training"; color1="#6a11cb"; color2="#2575fc"}
)

foreach ($ch in $chapters) {
    $file = "chapter$($ch.num)_*.html"
    $files = Get-ChildItem -Path . -Filter $file
    
    if ($files.Count -gt 0) {
        $filepath = $files[0].FullName
        Write-Host "Processing $filepath..." -ForegroundColor Green
        
        # Read file content
        $content = Get-Content $filepath -Raw -Encoding UTF8
        
        # Update the DOCTYPE and head section to remove cache-control and use consistent styling
        $content = $content -replace '<meta http-equiv="Cache-Control"[^>]+>', ''
        $content = $content -replace '<meta http-equiv="Pragma"[^>]+>', ''
        $content = $content -replace '<meta http-equiv="Expires"[^>]+>', ''
        
        # Update Chart.js CDN to use cloudflare
        $content = $content -replace 'https://cdn\.jsdelivr\.net/npm/chart\.js@3\.9\.1/dist/chart\.min\.js', 'https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js'
        
        # Fix body and container styling to remove min-height
        $content = $content -replace 'min-height: 100vh;', 'line-height: 1.6;'
        $content = $content -replace 'border-radius: 20px;', 'border-radius: 15px;'
        $content = $content -replace 'padding: 40px;(\s+)box-shadow:', 'overflow: hidden;$1}$1$1.header {$1    background: linear-gradient(135deg, ' + $ch.color1 + ' 0%, ' + $ch.color2 + ' 100%);$1    color: white;$1    padding: 40px;$1    text-align: center;$1}$1$1.header h1 {$1    font-size: 2.5em;$1    margin-bottom: 10px;$1}$1$1.header p {$1    font-size: 1.2em;$1    opacity: 0.9;$1}$1$1.content {$1    padding: 40px;$1}$1$1.container {$1    max-width: 1400px;$1    margin: 0 auto;$1    background: white;$1    border-radius: 15px;$1    box-shadow:'
        
        # Save updated content
        Set-Content -Path $filepath -Value $content -Encoding UTF8 -NoNewline
        Write-Host "Updated $filepath" -ForegroundColor Cyan
    }
}

Write-Host "`nAll chapters updated successfully!" -ForegroundColor Green
