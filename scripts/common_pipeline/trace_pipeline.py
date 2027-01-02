#!/usr/bin/env python3
"""Trace the actual build pipeline step by step to find where cross-references break."""

import base64
import json
import os
import sys
import tempfile
import subprocess
import shutil
from pathlib import Path
import re

# Minimal PNG fixture for the two figure references in the staged paper.
TEST_FIGURE_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="
)

def create_minimal_paper():
    """Create a minimal paper structure for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        paper_dir = os.path.join(temp_dir, "test_paper")
        os.makedirs(paper_dir)
        
        # Create minimal markdown files
        files = {
            "Abstract.md": "# Abstract\n\nThis is a test abstract.\n",
            "README.md": """# Test Paper

## Introduction

Testing cross-references.

## Figure: Overview {#fig:overview}

![Overview diagram](overview.png)

**Caption:** This is the overview diagram.
""",
            "Results.md": """# Results

The results are shown in Figure~\\ref{fig:overview} and Figure~\\ref{fig:analysis}.

## Figure: Analysis Results {#fig:analysis}

![Analysis results](analysis.png)

**Caption:** This shows the analysis results in detail.

## Discussion

As we can see from Figure~\\ref{fig:overview}, the approach works well.
"""
        }
        
        for filename, content in files.items():
            with open(os.path.join(paper_dir, filename), 'w') as f:
                f.write(content)
        
        return paper_dir

def test_concatenation_step():
    """Test the concatenation step specifically."""
    print("=== TESTING CONCATENATION STEP ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        paper_dir = os.path.join(temp_dir, "test_paper")
        os.makedirs(paper_dir)
        
        # Create test files
        files = {
            "file1.md": """# File 1

## Figure: First Figure {#fig:first}

![First](first.png)

**Caption:** First figure caption.
""",
            "file2.md": """# File 2

See Figure~\\ref{fig:first} and Figure~\\ref{fig:second}.

## Figure: Second Figure {#fig:second}

![Second](second.png)

**Caption:** Second figure caption.
"""
        }
        
        for filename, content in files.items():
            filepath = os.path.join(paper_dir, filename)
            with open(filepath, 'w') as f:
                f.write(content)
        
        # Simulate the concatenation process
        temp_file = os.path.join(temp_dir, "concatenated.md")
        with open(temp_file, 'w') as outf:
            for i, filename in enumerate(files.keys()):
                filepath = os.path.join(paper_dir, filename)
                with open(filepath, 'r') as inf:
                    content = inf.read()
                    outf.write(content)
                    if i < len(files) - 1:
                        outf.write('\f\n\n')  # Page break like in render_pdf.sh
        
        # Check the concatenated result
        with open(temp_file, 'r') as f:
            concatenated = f.read()
        
        print("Concatenated content:")
        print(concatenated)
        
        # Check figure definitions
        fig_pattern = r'## Figure: ([^{]+)\{#fig:([^}]+)\}'
        figs = re.findall(fig_pattern, concatenated)
        print(f"\nFigure definitions found: {len(figs)}")
        for title, fig_id in figs:
            print(f"  - {title.strip()}: #{fig_id}")
        
        # Check references
        ref_pattern = r'Figure~\\ref\{fig:([^}]+)\}'
        refs = re.findall(ref_pattern, concatenated)
        print(f"\nFigure references found: {len(refs)}")
        for ref_id in refs:
            print(f"  - \\ref{{fig:{ref_id}}}")
        
        return len(figs) >= 2 and len(refs) >= 2

def test_actual_render_script():
    """Test with the actual render script on a minimal example."""
    print("=== TESTING ACTUAL RENDER SCRIPT ===")
    
    original_dir = os.getcwd()
    
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Copy necessary files to temp directory
            temp_ant_dir = os.path.join(temp_dir, "ant")
            os.makedirs(temp_ant_dir)
            
            # Copy tools directory
            tools_src = os.path.join(original_dir, "tools")
            tools_dst = os.path.join(temp_ant_dir, "tools")
            shutil.copytree(tools_src, tools_dst)
            
            # Create minimal test paper
            paper_dir = os.path.join(temp_ant_dir, "papers", "test_paper")
            os.makedirs(paper_dir)
            os.makedirs(os.path.join(paper_dir, "assets", "mermaid"), exist_ok=True)
            
            files = {
                "Abstract.md": "# Abstract\n\nTest abstract.\n",
                "README.md": """# Test Paper

## Introduction

Testing cross-references.

## Figure: Overview Diagram {#fig:overview}

![Overview](overview.png)

**Caption:** This is the overview diagram showing the system architecture.
""",
                "Results.md": """# Results

The results are shown in Figure~\\ref{fig:overview} and Figure~\\ref{fig:analysis}.

## Figure: Analysis Results {#fig:analysis}

![Analysis](analysis.png)  

**Caption:** Detailed analysis results with statistical significance testing.

## Discussion

Figure~\\ref{fig:overview} demonstrates the effectiveness of our approach.
""",
                "references.bib": "@article{test2024,\n  title={Test},\n  author={Test Author},\n  year={2024}\n}\n"
            }
            
            for filename, content in files.items():
                with open(os.path.join(paper_dir, filename), 'w') as f:
                    f.write(content)
            
            config = {
                "paper": {"title": "Test Paper", "output_filename": "test_paper.pdf"},
                "content": {"files": ["Abstract.md", "README.md", "Results.md"]},
                "build": {"mermaid_preprocessing": False},
                "latex": {},
            }
            Path(paper_dir, "paper_config.yaml").write_text(
                json.dumps(config), encoding="utf-8"
            )
            for name in ("overview.png", "analysis.png"):
                Path(paper_dir, name).write_bytes(TEST_FIGURE_PNG)

            result = subprocess.run(
                ["bash", "tools/render_pdf.sh", "test_paper"],
                cwd=temp_ant_dir,
                env={**os.environ, "PYTHON_BIN": os.environ.get("PYTHON_BIN") or sys.executable},
                capture_output=True,
                text=True,
                timeout=60,
            )
            print("Render script output:")
            print(result.stdout)
            if result.stderr:
                print("Stderr:")
                print(result.stderr)
            if result.returncode != 0:
                print(f"Render script failed with status {result.returncode}")
                return False

            artifact = Path(temp_ant_dir, config["paper"]["output_filename"])
            if not artifact.is_file() or artifact.stat().st_size == 0:
                print(f"Render completed without producing {artifact.name}")
                return False
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"Error running render script: {exc}")
        return False

    return True

def main():
    """Run pipeline tracing tests."""
    print("🔍 Pipeline Tracing Tool")
    print("=" * 50)
    
    # Test concatenation
    concat_ok = test_concatenation_step()
    print(f"\nConcatenation test: {'✅' if concat_ok else '❌'}")
    
    # Test actual render script
    render_ok = test_actual_render_script()
    print(f"Render script test: {'✅' if render_ok else '❌'}")
    
    print("\n" + "=" * 50)
    print("📊 PIPELINE TRACING SUMMARY")
    print("=" * 50)
    print(f"Concatenation: {'✅' if concat_ok else '❌'}")
    print(f"Render script: {'✅' if render_ok else '❌'}")
    
    return 0 if (concat_ok and render_ok) else 1

if __name__ == "__main__":
    exit(main())
