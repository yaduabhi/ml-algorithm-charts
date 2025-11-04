#!/usr/bin/env python3
"""
LaTeX to PDF Compiler for ML Algorithms A3 Chart
© 2025 Abhishek Kumar. All Rights Reserved.
"""

import subprocess
import os
import sys
from pathlib import Path

def compile_latex_to_pdf():
    """Compile the LaTeX document to PDF"""
    
    # File paths
    tex_file = "ml_algorithms_a3_latex.tex"
    pdf_file = "ml_algorithms_a3_latex.pdf"
    
    if not os.path.exists(tex_file):
        print(f"❌ Error: {tex_file} not found!")
        return False
    
    print("📄 Compiling LaTeX to PDF...")
    print("📋 Document: ML Algorithms A3 Comprehensive Reference")
    print("©️ Copyright: Abhishek Kumar - All Rights Reserved")
    print()
    
    try:
        # First compilation
        print("🔄 First pass compilation...")
        result1 = subprocess.run([
            "pdflatex", 
            "-interaction=nonstopmode",
            tex_file
        ], capture_output=True, text=True, cwd=".")
        
        if result1.returncode != 0:
            print("❌ First pass failed!")
            print("Error output:")
            print(result1.stdout[-1000:])  # Last 1000 chars
            return False
        
        # Second compilation (for cross-references)
        print("🔄 Second pass compilation...")
        result2 = subprocess.run([
            "pdflatex",
            "-interaction=nonstopmode", 
            tex_file
        ], capture_output=True, text=True, cwd=".")
        
        if result2.returncode != 0:
            print("❌ Second pass failed!")
            print("Error output:")
            print(result2.stdout[-1000:])
            return False
            
        # Check if PDF was created
        if os.path.exists(pdf_file):
            file_size = os.path.getsize(pdf_file)
            print(f"✅ PDF generated successfully!")
            print(f"📁 Output file: {pdf_file}")
            print(f"📊 File size: {file_size:,} bytes")
            print(f"📄 Format: A3 Landscape")
            print("©️ Copyright protected content")
            
            # Clean up auxiliary files
            cleanup_files()
            return True
        else:
            print("❌ PDF file was not created!")
            return False
            
    except FileNotFoundError:
        print("❌ Error: pdflatex not found!")
        print("💡 Please install a LaTeX distribution (e.g., MiKTeX, TeX Live)")
        print("💡 Windows: Install MiKTeX from https://miktex.org/")
        print("💡 macOS: Install MacTeX from https://tug.org/mactex/")
        print("💡 Linux: sudo apt-get install texlive-full")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def cleanup_files():
    """Clean up auxiliary LaTeX files"""
    aux_extensions = ['.aux', '.log', '.out', '.toc', '.fls', '.fdb_latexmk']
    base_name = "ml_algorithms_a3_latex"
    
    for ext in aux_extensions:
        aux_file = base_name + ext
        if os.path.exists(aux_file):
            try:
                os.remove(aux_file)
                print(f"🗑️  Cleaned up: {aux_file}")
            except:
                pass  # Ignore cleanup errors

def convert_markdown_to_html():
    """Convert markdown to HTML for web viewing"""
    
    md_file = "ml_algorithms_a3_markdown.md" 
    html_file = "ml_algorithms_a3_markdown.html"
    
    if not os.path.exists(md_file):
        print(f"❌ Error: {md_file} not found!")
        return False
        
    print("🌐 Converting Markdown to HTML...")
    
    try:
        import markdown
        
        # Read markdown file
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        # Convert to HTML with extensions
        html = markdown.markdown(md_content, extensions=[
            'markdown.extensions.tables',
            'markdown.extensions.toc', 
            'markdown.extensions.codehilite',
            'markdown.extensions.fenced_code'
        ])
        
        # Add CSS styling
        html_with_css = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>ML Algorithms - Comprehensive Reference Guide</title>
            <style>
                body {{ 
                    font-family: 'Segoe UI', Arial, sans-serif; 
                    line-height: 1.6; 
                    max-width: 1200px; 
                    margin: 0 auto; 
                    padding: 20px;
                    background: #f8f9fa;
                }}
                h1, h2 {{ color: #2E86AB; }}
                h3 {{ color: #A23B72; }}
                code {{ 
                    background: #f1f1f1; 
                    padding: 2px 6px; 
                    border-radius: 3px;
                    font-family: 'Courier New', monospace;
                }}
                pre {{ 
                    background: #f8f8f8; 
                    padding: 15px; 
                    border-radius: 5px;
                    overflow-x: auto;
                }}
                table {{ 
                    width: 100%; 
                    border-collapse: collapse; 
                    margin: 20px 0;
                }}
                th, td {{ 
                    border: 1px solid #ddd; 
                    padding: 12px; 
                    text-align: left;
                }}
                th {{ 
                    background: #2E86AB; 
                    color: white;
                }}
                blockquote {{
                    background: #e8f4f8;
                    border-left: 4px solid #2E86AB;
                    padding: 15px;
                    margin: 20px 0;
                }}
                .copyright {{
                    background: #fff3cd;
                    border: 2px solid #ffc107;
                    padding: 20px;
                    margin: 30px 0;
                    border-radius: 8px;
                    text-align: center;
                }}
                @media print {{
                    body {{ background: white; }}
                }}
            </style>
        </head>
        <body>
            <div class="watermark" style="position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%) rotate(-45deg); font-size: 72px; color: rgba(0,0,0,0.05); z-index: -1; pointer-events: none;">
                Abhishek Kumar - All Rights Reserved
            </div>
            {html}
        </body>
        </html>
        """
        
        # Write HTML file
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_with_css)
            
        print(f"✅ HTML generated successfully!")
        print(f"📁 Output file: {html_file}")
        print("🌐 Ready for web viewing or PDF conversion via browser")
        return True
        
    except ImportError:
        print("❌ Error: markdown library not found!")
        print("💡 Install with: pip install markdown")
        return False
    except Exception as e:
        print(f"❌ Error converting markdown: {e}")
        return False

def main():
    """Main execution function"""
    print("📚 ML Algorithms A3 Document Generator")
    print("© 2025 Abhishek Kumar - All Rights Reserved")
    print("=" * 50)
    print()
    
    # Check available files
    tex_exists = os.path.exists("ml_algorithms_a3_latex.tex")
    md_exists = os.path.exists("ml_algorithms_a3_markdown.md")
    
    if not tex_exists and not md_exists:
        print("❌ No source files found!")
        print("💡 Expected: ml_algorithms_a3_latex.tex or ml_algorithms_a3_markdown.md")
        return
    
    success_count = 0
    
    # Compile LaTeX if available
    if tex_exists:
        print("📄 Processing LaTeX document...")
        if compile_latex_to_pdf():
            success_count += 1
        print()
    
    # Convert Markdown if available  
    if md_exists:
        print("📝 Processing Markdown document...")
        if convert_markdown_to_html():
            success_count += 1
        print()
    
    # Summary
    print("=" * 50)
    print(f"✅ Successfully processed {success_count} document(s)")
    
    if tex_exists and os.path.exists("ml_algorithms_a3_latex.pdf"):
        print("📄 LaTeX PDF: Ready for printing and professional use")
        
    if md_exists and os.path.exists("ml_algorithms_a3_markdown.html"):
        print("🌐 Markdown HTML: Ready for web viewing")
        
    print("©️ All generated content protected by copyright")
    print("📋 Created by: Abhishek Kumar")

if __name__ == "__main__":
    main()