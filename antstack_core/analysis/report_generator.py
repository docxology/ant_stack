"""Report generation utilities for veridical reporting.

This module provides comprehensive report generation capabilities including:
- Markdown report generation with statistical summaries
- JSON data export for supporting evidence
- Quality assessment and validation reporting
- Cross-references and figure integration

Following .cursorrules principles:
- Professional scientific documentation
- Reproducible analysis pipelines
- Comprehensive provenance tracking
- Clear separation of data and presentation
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Sequence

from .empirical_data import EmpiricalEvidence, CaseStudy


class ReportGenerator:
    """Comprehensive report generator for scientific analysis.

    This class handles the generation of professional scientific reports
    including executive summaries, detailed analysis results, and
    supporting data export.

    Attributes:
        output_dir: Directory for generated reports and data
        include_executive_summary: Whether to include executive summary
        include_detailed_analysis: Whether to include detailed analysis
        include_methodology: Whether to include methodology section
        include_references: Whether to include references section
    """

    def __init__(self,
                 output_dir: Path,
                 include_executive_summary: bool = True,
                 include_detailed_analysis: bool = True,
                 include_methodology: bool = True,
                 include_references: bool = True):
        """Initialize report generator.

        Args:
            output_dir: Directory for output files
            include_executive_summary: Include executive summary section
            include_detailed_analysis: Include detailed analysis section
            include_methodology: Include methodology section
            include_references: Include references section
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.include_executive_summary = include_executive_summary
        self.include_detailed_analysis = include_detailed_analysis
        self.include_methodology = include_methodology
        self.include_references = include_references

    def generate_comprehensive_report(self,
                                    evidence: EmpiricalEvidence,
                                    case_studies: List[CaseStudy],
                                    analysis_results: Dict[str, Any],
                                    title: str = "Comprehensive Complexity Energetics Analysis Report") -> Path:
        """Generate comprehensive report with complete empirical evidence.

        Args:
            evidence: Empirical evidence from analysis
            case_studies: List of case studies
            analysis_results: Complete analysis results
            title: Report title

        Returns:
            Path to generated report file
        """
        report_path = self.output_dir / "reports" / "comprehensive_analysis_report.md"
        report_path.parent.mkdir(exist_ok=True)

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"# {title}\n\n")
            f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Experiment ID:** {evidence.experiment_id}\n")
            f.write(f"**Data Points:** {sum(len(v) for v in evidence.raw_measurements.values())}\n\n")

            if self.include_executive_summary:
                self._write_executive_summary(f, evidence, case_studies)

            if self.include_detailed_analysis:
                self._write_detailed_analysis(f, evidence, case_studies)

            if self.include_methodology:
                self._write_methodology(f, evidence)

            if self.include_references:
                self._write_references(f)

        # Save supporting data
        self._save_supporting_data(evidence, case_studies, analysis_results)

        return report_path

    def _write_executive_summary(self, f, evidence: EmpiricalEvidence, case_studies: List[CaseStudy]):
        """Write executive summary section."""
        f.write("## Executive Summary\n\n")
        f.write("This report summarizes the supplied computational-complexity and energy data. ")
        f.write(f"Data source: {evidence.data_source}; source kind: {evidence.source_kind}. ")
        f.write("Descriptive precision does not establish significance, external validation, or replication.\n\n")
        f.write("### Supplied Hypothesis-Test Findings\n\n")

        # Statistical significance
        significant_findings = self._extract_significant_findings(evidence)
        if significant_findings:
            f.write("**Supplied statistically significant tests (not independently verified):**\n")
            for finding in significant_findings:
                f.write(f"{finding}\n")
            f.write("\n")
        else:
            f.write("No qualifying hypothesis-test records were supplied.\n\n")

        # Quality Assessment
        f.write("### Data Quality Assessment\n\n")
        f.write("**Validation Checks:**\n")
        for check, passed in evidence.validation_checks.items():
            status = "NOT PERFORMED / UNKNOWN" if passed is None else ("PASS" if passed is True else "FAIL")
            f.write(f"- {check.replace('_', ' ').title()}: {status}\n")

        f.write("\n**Quality Metrics:**\n")
        for metric, value in evidence.quality_metrics.items():
            rendered = "unavailable (not assessed)" if value is None else f"{value:.3f}"
            f.write(f"- {metric.replace('_', ' ').title()}: {rendered}\n")

        f.write("\n")

    def _write_detailed_analysis(self, f, evidence: EmpiricalEvidence, case_studies: List[CaseStudy]):
        """Write detailed analysis section."""
        f.write("## Detailed Analysis Results\n\n")

        # Raw Data Summary
        self._write_raw_data_summary(f, evidence)

        # Case Studies
        self._write_case_studies(f, case_studies)

    @staticmethod
    def _format_stat(value):
        return f"{value:g}" if isinstance(value, (int, float)) and math.isfinite(value) else "N/A"

    @classmethod
    def _format_interval(cls, interval):
        if interval is None or any(value is None or not math.isfinite(value) for value in interval):
            return "N/A"
        return f"[{cls._format_stat(interval[0])}, {cls._format_stat(interval[1])}]"

    def _write_raw_data_summary(self, f, evidence: EmpiricalEvidence):
        """Show unavailable singleton sampling statistics rather than invented precision."""
        confidence = evidence.analysis_parameters.get("statistics", {}).get("confidence_level", 0.95)
        f.write("### Raw Data Summary\n\n")
        f.write(f"| Parameter | N | Mean | Std | {100 * confidence:g}% percentile-bootstrap CI |\n")
        f.write("|-----------|---|------|-----|--------|\n")
        for key, values in evidence.raw_measurements.items():
            summary = evidence.get_parameter_summary(key)
            std = summary["std"] if len(values) > 1 else None
            interval = summary["confidence_interval"] if len(values) > 1 else None
            f.write(f"| {key} | {len(values)} | {self._format_stat(summary['mean'])} | {self._format_stat(std)} | {self._format_interval(interval)} |\n")
        f.write("\nN/A: sampling uncertainty cannot be estimated from a singleton. Degenerate intervals for repeated constants describe only the supplied resampling distribution.\n\n")

    def _write_case_studies(self, f, case_studies: List[CaseStudy]):
        """Write case studies section."""
        f.write("## Case Studies\n\n")
        for i, case in enumerate(case_studies, 1):
            f.write(f"### Case Study {i}: {case.title}\n\n")
            f.write(f"**Description:** {case.description}\n\n")

            f.write("**Experimental Conditions:**\n")
            for param, value in case.experimental_conditions.items():
                f.write(f"- {param}: {value}\n")

            f.write("\n**Primary Results:**\n")
            self._write_results_section(f, case.primary_results)

            f.write("\n**Statistical Analysis:**\n")
            self._write_results_section(f, case.statistical_analysis)

            f.write("\n**Reproducibility Metrics:**\n")
            for metric, value in case.reproducibility_metrics.items():
                f.write(f"- {metric.replace('_', ' ').title()}: {value:.3f}\n")

            f.write("\n**Limitations:**\n")
            for limitation in case.limitations:
                f.write(f"- {limitation}\n")

            f.write("\n**Implications:**\n")
            for implication in case.implications:
                f.write(f"- {implication}\n")

            f.write("\n")

    def _write_results_section(self, f, results: Dict[str, Any]):
        """Write results section with proper formatting."""
        for category, result_data in results.items():
            f.write(f"- **{category.replace('_', ' ').title()}:**\n")
            if isinstance(result_data, dict):
                for key, value in result_data.items():
                    if isinstance(value, (int, float)):
                        f.write(f"  - {key}: {value:.3f}\n")
                    else:
                        f.write(f"  - {key}: {value}\n")
            else:
                if isinstance(result_data, (int, float)):
                    f.write(f"  - Value: {result_data:.3f}\n")
                else:
                    f.write(f"  - Value: {result_data}\n")

    def _write_methodology(self, f, evidence: Optional[EmpiricalEvidence] = None):
        """Describe recorded methods only; never infer validation from a template."""
        f.write("## Methodology\n\n### Statistical Methods\n\n")
        method = evidence.analysis_parameters.get("statistics", {}) if evidence else {}
        if method:
            f.write(f"- Interval method: {method.get('interval_method', 'not recorded')}\n")
            f.write(f"- Resamples: {method.get('bootstrap_samples', 'not recorded')}\n")
            confidence = method.get("confidence_level")
            f.write(f"- Confidence level: {100 * confidence:g}%\n" if confidence is not None else "- Confidence level: not recorded\n")
            f.write(f"- Local random seed: {method.get('random_seed', 'not recorded')}\n")
        else:
            f.write("Statistical interval methods were not recorded.\n")
        f.write("\nStandard errors, where available, estimate sampling variation in the supplied values only. ")
        f.write("Quality scores are descriptive heuristics, not power or hypothesis tests. ")
        f.write("Cross-validation and independent replication are not established by this report; consult supplied validation records.\n\n")

    def _write_references(self, f):
        """Write references section."""
        f.write("## References\n\n")
        f.write("- Reproducible research practices: https://doi.org/10.1038/s41586-020-2196-x\n")
        f.write("- Statistical reporting standards: https://doi.org/10.1038/nmeth.2813\n")
        f.write("- Scientific transparency: https://doi.org/10.1371/journal.pcbi.1004668\n")
        f.write("- Bootstrap methods: https://doi.org/10.1214/aos/1176344552\n")
        f.write("- Energy scaling analysis: https://ieeexplore.ieee.org/document/8845760\n")

    def _extract_significant_findings(self, evidence: EmpiricalEvidence) -> List[str]:
        """Select explicit supplied tests, never classify narrow CIs as significance."""
        findings = []
        for name, record in evidence.hypothesis_tests.items():
            if not isinstance(record, dict):
                continue
            p_value = record.get("p_value")
            alpha = record.get("alpha")
            if (record.get("testable") is True and record.get("null_hypothesis")
                    and record.get("method")
                    and isinstance(p_value, (int, float)) and math.isfinite(p_value)
                    and isinstance(alpha, (int, float)) and math.isfinite(alpha)
                    and 0 <= p_value < alpha < 1):
                findings.append(f"- **{name}**: p={p_value:g}, alpha={alpha:g}; {record['method']}; null: {record['null_hypothesis']}")
        return findings

    def _save_supporting_data(self,
                            evidence: EmpiricalEvidence,
                            case_studies: List[CaseStudy],
                            analysis_results: Dict[str, Any]) -> None:
        """Save supporting data and analysis results."""
        data_dir = self.output_dir / "data"
        analysis_dir = self.output_dir / "analysis"
        data_dir.mkdir(exist_ok=True)
        analysis_dir.mkdir(exist_ok=True)

        # Save raw data
        data_path = data_dir / "raw_measurements.json"
        with open(data_path, 'w', encoding='utf-8') as f:
            json.dump({
                "experiment_id": evidence.experiment_id,
                "timestamp": evidence.timestamp,
                "raw_measurements": evidence.raw_measurements,
                "data_source": evidence.data_source,
                "source_kind": evidence.source_kind,
                "software_versions": evidence.software_versions,
                "hardware_specifications": evidence.hardware_specifications,
                "measurement_uncertainty": evidence.measurement_uncertainty
            }, f, indent=2, default=str)

        # Save statistical analysis
        stats_path = analysis_dir / "statistical_analysis.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump({
                "statistical_metrics": evidence.statistical_metrics,
                "confidence_intervals": evidence.confidence_intervals,
                "validation_checks": evidence.validation_checks,
                "quality_metrics": evidence.quality_metrics,
                "hypothesis_tests": evidence.hypothesis_tests,
                "analysis_parameters": evidence.analysis_parameters,
            }, f, indent=2, default=str)

        # Save case studies
        cases_path = analysis_dir / "case_studies.json"
        with open(cases_path, 'w', encoding='utf-8') as f:
            json.dump([case.to_dict() for case in case_studies], f, indent=2, default=str)

        # Save complete analysis results
        results_path = analysis_dir / "complete_analysis.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, default=str)

    def generate_summary_report(self,
                               evidence: EmpiricalEvidence,
                               case_studies: List[CaseStudy]) -> Path:
        """Generate concise summary report.

        Args:
            evidence: Empirical evidence
            case_studies: List of case studies

        Returns:
            Path to summary report
        """
        summary_path = self.output_dir / "reports" / "summary_report.md"
        summary_path.parent.mkdir(exist_ok=True)

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("# Analysis Summary Report\n\n")
            f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Experiment ID:** {evidence.experiment_id}\n\n")

            # Key metrics
            f.write("## Key Metrics\n\n")
            f.write(f"- **Total Data Points:** {sum(len(v) for v in evidence.raw_measurements.values())}\n")
            f.write(f"- **Parameters Analyzed:** {len(evidence.raw_measurements)}\n")
            f.write(f"- **Case Studies:** {len(case_studies)}\n")
            quality_score = evidence.get_quality_score()
            quality_text = "unavailable (not assessed)" if quality_score is None else f"{quality_score:.3f}"
            f.write(f"- **Quality Score:** {quality_text}\n")
            passed = sum(value is True for value in evidence.validation_checks.values())
            unknown = sum(value is None for value in evidence.validation_checks.values())
            f.write(f"- **Validation Checks Passed:** {passed}/{len(evidence.validation_checks)}; unknown/unperformed: {unknown}\n\n")

            # Parameter summary
            f.write("## Parameter Summary\n\n")
            confidence = evidence.analysis_parameters.get("statistics", {}).get("confidence_level", 0.95)
            f.write(f"| Parameter | Mean | Uncertainty | {100 * confidence:g}% percentile-bootstrap CI |\n")
            f.write("|-----------|------|-------------|--------|\n")

            for param in evidence.raw_measurements.keys():
                summary = evidence.get_parameter_summary(param)
                if summary:
                    interval = summary['confidence_interval'] if summary['n_measurements'] > 1 else None
                    f.write(f"| {param} | {self._format_stat(summary['mean'])} | {self._format_stat(summary['uncertainty'])} | {self._format_interval(interval)} |\n")

            f.write("\n")

        return summary_path
