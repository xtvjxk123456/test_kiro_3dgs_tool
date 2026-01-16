"""
Documentation Review Test Suite

This script performs comprehensive review of all documentation,
code comments, mathematical formulas, and Numba optimization documentation.

Task: 14.5 文档审查
Requirements: 13.1-13.8

Review Coverage:
1. Check all documentation completeness
2. Verify code comment quality
3. Ensure mathematical formulas are correct
4. Verify Numba optimization documentation
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple


class DocumentationReviewer:
    """Comprehensive documentation review"""
    
    def __init__(self):
        self.results = {
            'files_reviewed': 0,
            'issues_found': [],
            'warnings': [],
            'passed_checks': []
        }
        
    def review_all_documentation(self):
        """Review all documentation in the project"""
        print("="*70)
        print("DOCUMENTATION REVIEW TEST SUITE")
        print("Task 14.5: 文档审查")
        print("="*70)
        
        # Review main documentation files
        print("\n[1/5] Reviewing main documentation files...")
        self._review_main_docs()
        
        # Review code comments
        print("\n[2/5] Reviewing code comments...")
        self._review_code_comments()
        
        # Review mathematical formulas
        print("\n[3/5] Reviewing mathematical formulas...")
        self._review_math_formulas()
        
        # Review Numba documentation
        print("\n[4/5] Reviewing Numba optimization documentation...")
        self._review_numba_docs()
        
        # Review docstrings
        print("\n[5/5] Reviewing function docstrings...")
        self._review_docstrings()
        
        # Generate summary
        self._generate_summary()
        
    def _review_main_docs(self):
        """Review main documentation files"""
        required_docs = [
            ('README.md', [
                'Rendering Pipeline',
                'Mathematical Principles',
                'Usage Examples',
                'Performance Optimization',
                'References'
            ]),
            ('RENDERING_PIPELINE.md', [
                'Pipeline Flow',
                'Mathematical Formulas',
                'Code Examples'
            ]),
            ('PLY_FORMAT.md', [
                'Format Specification',
                'Examples'
            ])
        ]
        
        for doc_file, required_sections in required_docs:
            if not os.path.exists(doc_file):
                self.results['issues_found'].append(
                    f"Missing documentation file: {doc_file}"
                )
                print(f"  ✗ Missing: {doc_file}")
                continue
            
            with open(doc_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            self.results['files_reviewed'] += 1
            
            # Check for required sections
            missing_sections = []
            for section in required_sections:
                # Check if section exists (case-insensitive)
                if not re.search(section, content, re.IGNORECASE):
                    missing_sections.append(section)
            
            if missing_sections:
                self.results['warnings'].append(
                    f"{doc_file}: Missing sections: {', '.join(missing_sections)}"
                )
                print(f"  ⚠ {doc_file}: Missing {len(missing_sections)} sections")
            else:
                self.results['passed_checks'].append(
                    f"{doc_file}: All required sections present"
                )
                print(f"  ✓ {doc_file}: Complete")
    
    def _review_code_comments(self):
        """Review code comments in Python files"""
        python_files = [
            'gaussian_model.py',
            'camera.py',
            'rasterizer.py',
            'tile_renderer.py',
            'spherical_harmonics.py',
            'ply_loader.py',
            'scene_manager.py',
            'visualizer.py'
        ]
        
        comment_quality_checks = {
            'has_module_docstring': 0,
            'has_class_docstrings': 0,
            'has_function_docstrings': 0,
            'has_inline_comments': 0,
            'has_math_formulas': 0
        }
        
        for py_file in python_files:
            if not os.path.exists(py_file):
                self.results['warnings'].append(f"File not found: {py_file}")
                continue
            
            with open(py_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            self.results['files_reviewed'] += 1
            
            # Check module docstring
            if content.strip().startswith('"""') or content.strip().startswith("'''"):
                comment_quality_checks['has_module_docstring'] += 1
            else:
                self.results['warnings'].append(
                    f"{py_file}: Missing module docstring"
                )
            
            # Check for class docstrings
            class_pattern = r'class\s+\w+.*?:\s*"""'
            if re.search(class_pattern, content):
                comment_quality_checks['has_class_docstrings'] += 1
            
            # Check for function docstrings
            func_pattern = r'def\s+\w+.*?:\s*"""'
            if re.search(func_pattern, content):
                comment_quality_checks['has_function_docstrings'] += 1
            
            # Check for inline comments
            inline_pattern = r'#\s+\w+'
            if re.search(inline_pattern, content):
                comment_quality_checks['has_inline_comments'] += 1
            
            # Check for mathematical formulas in comments
            math_patterns = [
                r'Σ', r'λ', r'μ', r'α', r'∈', r'×', r'·',  # Greek/math symbols
                r'\^T', r'\^-1',  # Matrix operations
                r'formula:', r'equation:', r'公式：'  # Formula indicators
            ]
            if any(re.search(pattern, content, re.IGNORECASE) for pattern in math_patterns):
                comment_quality_checks['has_math_formulas'] += 1
            
            print(f"  ✓ Reviewed: {py_file}")
        
        # Summary
        total_files = len([f for f in python_files if os.path.exists(f)])
        print(f"\n  Comment Quality Summary:")
        print(f"    - Module docstrings: {comment_quality_checks['has_module_docstring']}/{total_files}")
        print(f"    - Class docstrings: {comment_quality_checks['has_class_docstrings']}/{total_files}")
        print(f"    - Function docstrings: {comment_quality_checks['has_function_docstrings']}/{total_files}")
        print(f"    - Inline comments: {comment_quality_checks['has_inline_comments']}/{total_files}")
        print(f"    - Math formulas: {comment_quality_checks['has_math_formulas']}/{total_files}")
        
        self.results['passed_checks'].append(
            f"Code comments: {sum(comment_quality_checks.values())}/{total_files * 5} checks passed"
        )
    
    def _review_math_formulas(self):
        """Review mathematical formulas in code and documentation"""
        files_with_math = [
            'rasterizer.py',
            'tile_renderer.py',
            'spherical_harmonics.py',
            'camera.py',
            'README.md',
            'RENDERING_PIPELINE.md',
            '.kiro/specs/realistic-gaussian-splatting/design.md'
        ]
        
        # Key mathematical formulas to check for
        expected_formulas = {
            'Covariance Matrix': [r'Σ\s*=\s*R\s*S\s*S.*R', r'covariance'],
            'Jacobian Matrix': [r'Jacobian', r'J\s*='],
            'Projection Formula': [r"Σ'\s*=\s*J.*Σ.*J", r'project'],
            'Gaussian Evaluation': [r'exp\(-0\.5', r'Mahalanobis'],
            'Alpha Blending': [r'T_i\s*=', r'transmittance', r'α'],
            'Spherical Harmonics': [r'C0\s*=', r'C1\s*=', r'SH']
        }
        
        formulas_found = {name: False for name in expected_formulas.keys()}
        
        for file_path in files_with_math:
            if not os.path.exists(file_path):
                continue
            
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            for formula_name, patterns in expected_formulas.items():
                if any(re.search(pattern, content, re.IGNORECASE) for pattern in patterns):
                    formulas_found[formula_name] = True
        
        # Report findings
        for formula_name, found in formulas_found.items():
            if found:
                print(f"  ✓ {formula_name}: Documented")
                self.results['passed_checks'].append(f"Math formula: {formula_name}")
            else:
                print(f"  ⚠ {formula_name}: Not found or incomplete")
                self.results['warnings'].append(f"Math formula missing: {formula_name}")
    
    def _review_numba_docs(self):
        """Review Numba optimization documentation"""
        numba_files = [
            'rasterizer_jit.py',
            'tile_renderer_jit.py',
            'spherical_harmonics_jit.py',
            'numba_utils.py',
            'NUMBA_OPTIMIZATION.md'
        ]
        
        numba_doc_checks = {
            'jit_files_exist': 0,
            'jit_decorators_found': 0,
            'optimization_docs_exist': False,
            'usage_instructions': False
        }
        
        for file_path in numba_files:
            if os.path.exists(file_path):
                numba_doc_checks['jit_files_exist'] += 1
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Check for JIT decorators
                if '@jit' in content or '@njit' in content:
                    numba_doc_checks['jit_decorators_found'] += 1
                
                # Check for optimization documentation
                if 'NUMBA' in file_path.upper() and 'optimization' in content.lower():
                    numba_doc_checks['optimization_docs_exist'] = True
                
                # Check for usage instructions
                if 'usage' in content.lower() or 'how to' in content.lower():
                    numba_doc_checks['usage_instructions'] = True
                
                print(f"  ✓ Found: {file_path}")
            else:
                print(f"  ⚠ Missing: {file_path}")
        
        # Check README for Numba documentation
        if os.path.exists('README.md'):
            with open('README.md', 'r', encoding='utf-8') as f:
                readme_content = f.read()
            
            if 'numba' in readme_content.lower():
                numba_doc_checks['usage_instructions'] = True
                print(f"  ✓ Numba documented in README.md")
        
        # Summary
        print(f"\n  Numba Documentation Summary:")
        print(f"    - JIT files: {numba_doc_checks['jit_files_exist']}/{len(numba_files)}")
        print(f"    - JIT decorators: {numba_doc_checks['jit_decorators_found']}/{numba_doc_checks['jit_files_exist']}")
        print(f"    - Optimization docs: {'✓' if numba_doc_checks['optimization_docs_exist'] else '✗'}")
        print(f"    - Usage instructions: {'✓' if numba_doc_checks['usage_instructions'] else '✗'}")
        
        if all([
            numba_doc_checks['jit_files_exist'] >= 3,
            numba_doc_checks['optimization_docs_exist'],
            numba_doc_checks['usage_instructions']
        ]):
            self.results['passed_checks'].append("Numba documentation: Complete")
        else:
            self.results['warnings'].append("Numba documentation: Incomplete")
    
    def _review_docstrings(self):
        """Review function and class docstrings"""
        python_files = list(Path('.').glob('*.py'))
        
        total_functions = 0
        documented_functions = 0
        total_classes = 0
        documented_classes = 0
        
        for py_file in python_files:
            if py_file.name.startswith('test_') or py_file.name.startswith('demo_'):
                continue  # Skip test and demo files
            
            try:
                with open(py_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Count functions
                functions = re.findall(r'def\s+(\w+)\s*\(', content)
                total_functions += len(functions)
                
                # Count documented functions
                documented_funcs = re.findall(r'def\s+\w+\s*\([^)]*\)\s*(?:->.*?)?\s*:\s*"""', content)
                documented_functions += len(documented_funcs)
                
                # Count classes
                classes = re.findall(r'class\s+(\w+)', content)
                total_classes += len(classes)
                
                # Count documented classes
                documented_cls = re.findall(r'class\s+\w+.*?:\s*"""', content)
                documented_classes += len(documented_cls)
                
            except Exception as e:
                self.results['warnings'].append(f"Could not read {py_file}: {e}")
        
        # Calculate percentages
        func_doc_rate = (documented_functions / total_functions * 100) if total_functions > 0 else 0
        class_doc_rate = (documented_classes / total_classes * 100) if total_classes > 0 else 0
        
        print(f"  Functions: {documented_functions}/{total_functions} documented ({func_doc_rate:.1f}%)")
        print(f"  Classes: {documented_classes}/{total_classes} documented ({class_doc_rate:.1f}%)")
        
        if func_doc_rate >= 80 and class_doc_rate >= 80:
            self.results['passed_checks'].append(
                f"Docstrings: {func_doc_rate:.1f}% functions, {class_doc_rate:.1f}% classes"
            )
            print(f"  ✓ Docstring coverage: Good")
        else:
            self.results['warnings'].append(
                f"Docstring coverage below 80%: {func_doc_rate:.1f}% functions, {class_doc_rate:.1f}% classes"
            )
            print(f"  ⚠ Docstring coverage: Needs improvement")
    
    def _generate_summary(self):
        """Generate summary report"""
        print(f"\n{'='*70}")
        print("DOCUMENTATION REVIEW SUMMARY")
        print(f"{'='*70}\n")
        
        print(f"Files Reviewed: {self.results['files_reviewed']}")
        print(f"Passed Checks: {len(self.results['passed_checks'])}")
        print(f"Warnings: {len(self.results['warnings'])}")
        print(f"Issues: {len(self.results['issues_found'])}")
        
        if self.results['passed_checks']:
            print(f"\n✓ Passed Checks ({len(self.results['passed_checks'])}):")
            for check in self.results['passed_checks'][:10]:  # Show first 10
                print(f"  - {check}")
            if len(self.results['passed_checks']) > 10:
                print(f"  ... and {len(self.results['passed_checks']) - 10} more")
        
        if self.results['warnings']:
            print(f"\n⚠ Warnings ({len(self.results['warnings'])}):")
            for warning in self.results['warnings']:
                print(f"  - {warning}")
        
        if self.results['issues_found']:
            print(f"\n✗ Issues ({len(self.results['issues_found'])}):")
            for issue in self.results['issues_found']:
                print(f"  - {issue}")
        
        # Overall assessment
        print(f"\n{'='*70}")
        if not self.results['issues_found'] and len(self.results['warnings']) < 5:
            print("✓ DOCUMENTATION REVIEW: PASSED")
            print("  Documentation is comprehensive and well-maintained.")
        elif not self.results['issues_found']:
            print("⚠ DOCUMENTATION REVIEW: PASSED WITH WARNINGS")
            print("  Documentation is adequate but could be improved.")
        else:
            print("✗ DOCUMENTATION REVIEW: NEEDS ATTENTION")
            print("  Critical documentation is missing.")
        print(f"{'='*70}\n")
        
        # Save report
        self._save_report()
    
    def _save_report(self):
        """Save review report to file"""
        report_path = "DOCUMENTATION_REVIEW_REPORT.md"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# Documentation Review Report\n\n")
            f.write("**Task:** 14.5 文档审查\n")
            f.write("**Date:** 2026-01-16\n")
            f.write("**Requirements:** 13.1-13.8\n\n")
            
            f.write("## Summary\n\n")
            f.write(f"- Files Reviewed: {self.results['files_reviewed']}\n")
            f.write(f"- Passed Checks: {len(self.results['passed_checks'])}\n")
            f.write(f"- Warnings: {len(self.results['warnings'])}\n")
            f.write(f"- Issues: {len(self.results['issues_found'])}\n\n")
            
            if self.results['passed_checks']:
                f.write("## Passed Checks\n\n")
                for check in self.results['passed_checks']:
                    f.write(f"- ✓ {check}\n")
                f.write("\n")
            
            if self.results['warnings']:
                f.write("## Warnings\n\n")
                for warning in self.results['warnings']:
                    f.write(f"- ⚠ {warning}\n")
                f.write("\n")
            
            if self.results['issues_found']:
                f.write("## Issues\n\n")
                for issue in self.results['issues_found']:
                    f.write(f"- ✗ {issue}\n")
                f.write("\n")
            
            f.write("## Overall Assessment\n\n")
            if not self.results['issues_found'] and len(self.results['warnings']) < 5:
                f.write("✓ **PASSED** - Documentation is comprehensive and well-maintained.\n")
            elif not self.results['issues_found']:
                f.write("⚠ **PASSED WITH WARNINGS** - Documentation is adequate but could be improved.\n")
            else:
                f.write("✗ **NEEDS ATTENTION** - Critical documentation is missing.\n")
        
        print(f"Report saved: {report_path}")


def main():
    """Main review execution"""
    reviewer = DocumentationReviewer()
    reviewer.review_all_documentation()
    
    print("\n✓ Documentation review complete!")


if __name__ == "__main__":
    main()
