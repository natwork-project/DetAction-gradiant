#!/usr/bin/env bash
set -Eeuo pipefail

readonly SCRIPT_NAME="${0##*/}"
readonly MIN_VERSION_MAJOR=26
readonly MIN_VERSION_MINOR=4
readonly MIN_VERSION_PATCH=0
readonly PATCH_FUZZ=0
readonly INSTALLER_VERSION="3.0"
MODE="apply"

usage() {
  cat <<USAGE
Usage:
  ${SCRIPT_NAME} [--check] /path/to/ocudu

Options:
  --check   Validate the OCUDU version and source compatibility without changing it.
  --version Print the installer revision.
  -h, --help
            Show this help.

The installer accepts OCUDU 26.04.0 or any later numeric version when the
affected source regions are compatible. The two scheduler metrics handler files
are located by C++ symbol, so they may be moved or renamed. By default, the
script creates a timestamped .tar.gz backup beside the project, applies the
PHY-to-RIC metrics patch, and verifies the installed patch.
Includes source profiles for 26.04 and 26.10; future versions must pass full
source-context checks. Tested 26.10 source: f7fcdaef8d720e81d8bb10a6f7b3a97f4828f05c.
USAGE
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

if [[ ${1:-} == "--check" ]]; then
  MODE="check"
  shift
elif [[ ${1:-} == "--version" ]]; then
  printf "OCUDU PHY metrics installer %s\n" "$INSTALLER_VERSION"
  exit 0
elif [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
  usage
  exit 0
fi

[[ $# -eq 1 ]] || { usage >&2; exit 2; }

printf "OCUDU PHY metrics installer %s\n" "$INSTALLER_VERSION"

for command_name in awk cat date grep mktemp patch tar; do
  command -v "$command_name" >/dev/null 2>&1 || die "Required command not found: $command_name"
done

TARGET_INPUT=$1
[[ -d "$TARGET_INPUT" ]] || die "Directory not found: $TARGET_INPUT"
TARGET=$(cd -- "$TARGET_INPUT" && pwd -P)

readonly VERSION_FILE="$TARGET/cmake/modules/version.cmake"
[[ -f "$TARGET/CMakeLists.txt" && -f "$VERSION_FILE" ]] || \
  die "The selected directory does not look like an OCUDU source root: $TARGET"

extract_version_component() {
  local variable_name=$1
  awk -v variable_name="$variable_name" '
    {
      pattern = "set\\(" variable_name "[[:space:]]+"
      if ($0 ~ pattern) {
        line = $0
        sub(".*set\\(" variable_name "[[:space:]]+", "", line)
        sub("[^0-9].*$", "", line)
        print line
        exit
      }
    }
  ' "$VERSION_FILE"
}

VERSION_MAJOR=$(extract_version_component OCUDU_VERSION_MAJOR)
VERSION_MINOR=$(extract_version_component OCUDU_VERSION_MINOR)
VERSION_PATCH=$(extract_version_component OCUDU_VERSION_PATCH)

[[ $VERSION_MAJOR =~ ^[0-9]+$ && $VERSION_MINOR =~ ^[0-9]+$ && $VERSION_PATCH =~ ^[0-9]+$ ]] || \
  die "Could not read a numeric OCUDU version from: $VERSION_FILE"

VERSION_MAJOR_NUMBER=$((10#$VERSION_MAJOR))
VERSION_MINOR_NUMBER=$((10#$VERSION_MINOR))
VERSION_PATCH_NUMBER=$((10#$VERSION_PATCH))
DETECTED_VERSION="${VERSION_MAJOR}.${VERSION_MINOR}.${VERSION_PATCH}"

version_is_supported() {
  (( VERSION_MAJOR_NUMBER > MIN_VERSION_MAJOR )) && return 0
  (( VERSION_MAJOR_NUMBER < MIN_VERSION_MAJOR )) && return 1
  (( VERSION_MINOR_NUMBER > MIN_VERSION_MINOR )) && return 0
  (( VERSION_MINOR_NUMBER < MIN_VERSION_MINOR )) && return 1
  (( VERSION_PATCH_NUMBER >= MIN_VERSION_PATCH ))
}

version_is_supported || \
  die "OCUDU $DETECTED_VERSION is older than the minimum supported version 26.4.0."

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ocudu-phy-metrics.XXXXXXXX")
cleanup() {
  rm -rf -- "$TEMP_DIR"
}
trap cleanup EXIT

AFFECTED_FILES="$TEMP_DIR/affected-files.txt"
PATCH_FILE="$TEMP_DIR/ocudu-phy-metrics.patch"
LEGACY_PATCH="$TEMP_DIR/26-04.patch"
CURRENT_PATCH="$TEMP_DIR/26-10.patch"

locate_scheduler_file() {
  local preferred_path=$1
  local filename_glob=$2
  local required_symbol=$3
  local description=$4
  local -a matches=()

  if [[ -f "$TARGET/$preferred_path" ]]; then
    printf '%s\n' "$preferred_path"
    return 0
  fi

  while IFS= read -r match; do
    matches+=("${match#"$TARGET/"}")
  done < <(grep -RIlF --include="$filename_glob" -- "$required_symbol" "$TARGET/lib/scheduler" 2>/dev/null || true)

  if (( ${#matches[@]} == 0 )); then
    printf 'Could not locate the %s. Expected symbol: %s\n' "$description" "$required_symbol" >&2
    return 1
  fi
  if (( ${#matches[@]} > 1 )); then
    printf 'Found multiple candidates for the %s:\n' "$description" >&2
    printf '  %s\n' "${matches[@]}" >&2
    return 1
  fi

  printf '%s\n' "${matches[0]}"
}

SCHED_METRICS_CPP=$(locate_scheduler_file \
  "lib/scheduler/logging/scheduler_metrics_handler.cpp" \
  "*.cpp" \
  "cell_metrics_handler::handle_crc_indication" \
  "scheduler metrics implementation") || \
  die "The scheduler metrics implementation could not be discovered. No files were changed."

SCHED_METRICS_H=$(locate_scheduler_file \
  "lib/scheduler/logging/scheduler_metrics_handler.h" \
  "*.h" \
  "class cell_metrics_handler final" \
  "scheduler metrics header") || \
  die "The scheduler metrics header could not be discovered. No files were changed."

printf 'Scheduler metrics implementation discovered at:\n  %s\n  %s\n' \
  "$SCHED_METRICS_CPP" "$SCHED_METRICS_H"

cat >"$AFFECTED_FILES" <<'AFFECTED_FILE_LIST'
apps/helpers/metrics/json_generators/o_du_low.cpp
apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
include/ocudu/fapi/p7/messages/crc_indication.h
include/ocudu/mac/mac_cell_control_information_handler.h
include/ocudu/phy/metrics/phy_metrics_reports.h
include/ocudu/phy/upper/upper_phy_metrics.h
include/ocudu/scheduler/scheduler_feedback_handler.h
include/ocudu/scheduler/scheduler_metrics.h
lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
lib/phy/upper/upper_phy_factories.cpp
AFFECTED_FILE_LIST

printf '%s\n%s\n' "$SCHED_METRICS_CPP" "$SCHED_METRICS_H" >>"$AFFECTED_FILES"

missing_files=()
while IFS= read -r relative_path; do
  [[ ! -L "$TARGET/$relative_path" ]] || die "Refusing to patch symbolic link: $relative_path"
  [[ -f "$TARGET/$relative_path" ]] || missing_files+=("$relative_path")
done <"$AFFECTED_FILES"

if (( ${#missing_files[@]} > 0 )); then
  printf 'OCUDU %s is new enough, but required source files are missing:\n' "$DETECTED_VERSION" >&2
  printf '  %s\n' "${missing_files[@]}" >&2
  die "This source layout is not compatible. No files were changed."
fi

cat >"$LEGACY_PATCH" <<'OCUDU_PHY_METRICS_PATCH'
diff --git a/apps/helpers/metrics/json_generators/o_du_low.cpp b/apps/helpers/metrics/json_generators/o_du_low.cpp
index 712fc26..40235e0 100644
--- a/apps/helpers/metrics/json_generators/o_du_low.cpp
+++ b/apps/helpers/metrics/json_generators/o_du_low.cpp
@@ -6,6 +6,7 @@
 #include "apps/helpers/metrics/helpers.h"
 #include "generator_helpers.h"
 #include "ocudu/du/du_low/o_du_low_metrics.h"
+#include <limits>
 
 using namespace ocudu;
 using namespace app_helpers;
@@ -241,6 +242,12 @@ static nlohmann::json generate_algorithm_efficiency(const upper_phy_pusch_metric
   json["evm"]     = validate_fp_value(metrics.evm);
   json["sinr_db"] = validate_fp_value(metrics.sinr_dB);
 
+  json["cfo_hz"]  = validate_fp_value(metrics.cfo_Hz.value_or(std::numeric_limits<float>::quiet_NaN()));
+  json["epre_db"] = validate_fp_value(metrics.epre_dB.value_or(std::numeric_limits<float>::quiet_NaN()));
+  if (metrics.t_align.has_value()) {
+    json["time_alignment_tc"] = metrics.t_align->to_Tc();
+  }
+
   return json;
 }
 
diff --git a/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp b/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
index 64e33fb..0124da6 100644
--- a/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
+++ b/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
@@ -9,6 +9,7 @@
 #include "apps/services/remote_control/remote_server_metrics_gateway.h"
 #include "ocudu/du/du_low/o_du_low_metrics.h"
 #include "ocudu/support/format/fmt_to_c_str.h"
+#include <limits>
 
 using namespace ocudu;
 using namespace app_helpers;
@@ -272,6 +273,19 @@ static void log_upper_phy_metrics_verbose(fmt::basic_memory_buffer<char, str_buf
   fmt::format_to(
       std::back_inserter(buffer), "     |------> Decoder: {:.2f} % (multi-threaded)\n", pusch_wait_time_percent);
 
+  fmt::format_to(std::back_inserter(buffer),
+                 "{:<25} bler={:.2f}, evm={:.2f}, sinr={:.2f} dB, cfo={:.2f} Hz, epre={:.2f} dB\n",
+                 "  Algo efficiency:",
+                 validate_fp_value(pusch_proc.decoding_bler),
+                 validate_fp_value(pusch_proc.evm),
+                 validate_fp_value(pusch_proc.sinr_dB),
+                 validate_fp_value(pusch_proc.cfo_Hz.value_or(std::numeric_limits<float>::quiet_NaN())),
+                 validate_fp_value(pusch_proc.epre_dB.value_or(std::numeric_limits<float>::quiet_NaN())));
+  if (pusch_proc.t_align.has_value()) {
+    fmt::format_to(
+        std::back_inserter(buffer), " time_alignment_s={:.9f}\n", pusch_proc.t_align->to_seconds<double>());
+  }
+
   // CPU consumption.
   double metric_period_us   = static_cast<double>(upper_metrics.metrics_period.count());
   double ldpc_enc_cpu_usage = 100.0 * ldpc_encoder.cpu_usage_us / metric_period_us;
diff --git a/include/ocudu/fapi/p7/messages/crc_indication.h b/include/ocudu/fapi/p7/messages/crc_indication.h
index 1c4d86e..f47ef8f 100644
--- a/include/ocudu/fapi/p7/messages/crc_indication.h
+++ b/include/ocudu/fapi/p7/messages/crc_indication.h
@@ -22,6 +22,12 @@ struct crc_ind_pdu {
   std::optional<phy_time_unit> timing_advance_offset;
   uint16_t                     rssi;
   uint16_t                     rsrp;
+  /// OCUDU-internal PUSCH carrier frequency offset in hertz.
+  std::optional<float> cfo_Hz;
+  /// OCUDU-internal PUSCH energy per resource element in decibels.
+  std::optional<float> epre_dB;
+  /// OCUDU-internal PUSCH error vector magnitude.
+  std::optional<float> evm;
 };
 
 /// CRC indication message.
diff --git a/include/ocudu/mac/mac_cell_control_information_handler.h b/include/ocudu/mac/mac_cell_control_information_handler.h
index b8d5150..30efb38 100644
--- a/include/ocudu/mac/mac_cell_control_information_handler.h
+++ b/include/ocudu/mac/mac_cell_control_information_handler.h
@@ -30,6 +30,12 @@ struct mac_crc_pdu {
   std::optional<float> ul_sinr_dB;
   /// PUSCH RSRP value in dBFS.
   std::optional<float> ul_rsrp_dBFS;
+  /// PUSCH carrier frequency offset in hertz.
+  std::optional<float> cfo_Hz;
+  /// PUSCH energy per resource element in decibels.
+  std::optional<float> epre_dB;
+  /// PUSCH error vector magnitude.
+  std::optional<float> evm;
   /// Time alignment.
   std::optional<phy_time_unit> time_advance_offset;
 };
diff --git a/include/ocudu/phy/metrics/phy_metrics_reports.h b/include/ocudu/phy/metrics/phy_metrics_reports.h
index 5cd083b..978b22e 100644
--- a/include/ocudu/phy/metrics/phy_metrics_reports.h
+++ b/include/ocudu/phy/metrics/phy_metrics_reports.h
@@ -6,6 +6,7 @@
 
 #include "ocudu/phy/upper/channel_coding/crc_calculator.h"
 #include "ocudu/ran/sch/modulation_scheme.h"
+#include "ocudu/ran/phy_time_unit.h"
 #include "ocudu/ran/slot_point.h"
 #include "ocudu/support/resource_usage/resource_usage_utils.h"
 #include "ocudu/support/units.h"
@@ -89,6 +90,12 @@ struct pusch_processor_metrics {
   float sinr_dB;
   /// EVM value extracted from channel estimator.
   float evm;
+  /// Carrier frequency offset in hertz extracted from the channel estimator.
+  std::optional<float> cfo_Hz;
+  /// Energy per resource element in decibels extracted from the channel estimator.
+  std::optional<float> epre_dB;
+  /// Time alignment extracted from the channel estimator.
+  std::optional<phy_time_unit> t_align;
 };
 
 /// Collects scrambling metrics for PDSCH and PUSCH.
diff --git a/include/ocudu/phy/upper/upper_phy_metrics.h b/include/ocudu/phy/upper/upper_phy_metrics.h
index da1757c..a43a355 100644
--- a/include/ocudu/phy/upper/upper_phy_metrics.h
+++ b/include/ocudu/phy/upper/upper_phy_metrics.h
@@ -4,8 +4,10 @@
 
 #pragma once
 
+#include "ocudu/ran/phy_time_unit.h"
 #include "ocudu/ran/slot_point.h"
 #include <chrono>
+#include <optional>
 #include <utility>
 
 namespace ocudu {
@@ -239,6 +241,12 @@ struct upper_phy_pusch_metrics {
     float sinr_dB;
     /// EVM value extracted from channel estimator.
     float evm;
+    /// Carrier frequency offset in hertz extracted from the channel estimator.
+    std::optional<float> cfo_Hz;
+    /// Energy per resource element in decibels extracted from the channel estimator.
+    std::optional<float> epre_dB;
+    /// Time alignment extracted from the channel estimator.
+    std::optional<phy_time_unit> t_align;
     /// Decoding BLER.
     double decoding_bler;
   };
diff --git a/include/ocudu/scheduler/scheduler_feedback_handler.h b/include/ocudu/scheduler/scheduler_feedback_handler.h
index d999e69..8d4cf04 100644
--- a/include/ocudu/scheduler/scheduler_feedback_handler.h
+++ b/include/ocudu/scheduler/scheduler_feedback_handler.h
@@ -57,6 +57,12 @@ struct ul_crc_pdu_indication {
   std::optional<float> ul_rsrp_dBFS;
   /// Timing Advance Offset measured for the UE.
   std::optional<phy_time_unit> time_advance_offset;
+  /// PUSCH carrier frequency offset in hertz.
+  std::optional<float> cfo_Hz;
+  /// PUSCH energy per resource element in decibels.
+  std::optional<float> epre_dB;
+  /// PUSCH error vector magnitude.
+  std::optional<float> evm;
 };
 
 /// UL HARQ CRC indication for a given UE PDU.
diff --git a/include/ocudu/scheduler/scheduler_metrics.h b/include/ocudu/scheduler/scheduler_metrics.h
index 4b5d9d5..ec49a63 100644
--- a/include/ocudu/scheduler/scheduler_metrics.h
+++ b/include/ocudu/scheduler/scheduler_metrics.h
@@ -5,6 +5,7 @@
 #pragma once
 
 #include "ocudu/ran/du_types.h"
+#include "ocudu/ran/phy_time_unit.h"
 #include "ocudu/ran/pci.h"
 #include "ocudu/ran/rnti.h"
 #include "ocudu/ran/sch/sch_mcs.h"
@@ -44,6 +45,14 @@ struct scheduler_ue_metrics {
   float pusch_rsrp_db;
   /// SNR in dB estimated for the PUCCH.
   float pucch_snr_db;
+  /// Last PUSCH carrier frequency offset in hertz observed in the reporting interval.
+  std::optional<float> cfo_Hz;
+  /// Last PUSCH energy per resource element in decibels observed in the reporting interval.
+  std::optional<float> epre_dB;
+  /// Last PUSCH error vector magnitude observed in the reporting interval.
+  std::optional<float> evm;
+  /// Last PUSCH time alignment observed in the reporting interval.
+  std::optional<phy_time_unit> t_align;
   /// Average MCS index used for UL grants.
   sch_mcs_index ul_mcs;
   /// Number of RBs used for PUSCH.
diff --git a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
index cf8ea94..ffc31d2 100644
--- a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
+++ b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
@@ -19,6 +19,82 @@ e2sm_kpm_du_meas_provider_impl::e2sm_kpm_du_meas_provider_impl(odu::f1ap_ue_id_t
   supported_metrics.emplace(
       "RSRQ", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_rsrq});
 
+  // Local scheduler and PUSCH measurements exposed to the RIC through E2SM-KPM.
+  supported_metrics.emplace("PUSCH-SNR-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_snr_db});
+  supported_metrics.emplace("PUCCH-SNR-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pucch_snr_db});
+  supported_metrics.emplace("PUSCH-RSRP-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_rsrp_db});
+  supported_metrics.emplace("DL-BRATE-KBPS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_brate_kbps});
+  supported_metrics.emplace("UL-BRATE-KBPS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_ul_brate_kbps});
+  supported_metrics.emplace(
+      "BSR", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_bsr});
+  supported_metrics.emplace("SR-COUNT",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_sr_count});
+  supported_metrics.emplace(
+      "DL-BS", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_bs});
+  supported_metrics.emplace("AVG-CE-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_ce_delay_ms});
+  supported_metrics.emplace("MAX-CE-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_max_ce_delay_ms});
+  supported_metrics.emplace("AVG-CRC-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_crc_delay_ms});
+  supported_metrics.emplace("MAX-CRC-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_max_crc_delay_ms});
+  supported_metrics.emplace(
+      "AVG-PUSCH-HARQ-DELAY-MS",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_pusch_harq_delay_ms});
+  supported_metrics.emplace(
+      "AVG-PUCCH-HARQ-DELAY-MS",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_pucch_harq_delay_ms});
+  supported_metrics.emplace("DL-NOF-OK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_nof_ok});
+  supported_metrics.emplace("DL-NOF-NOK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_nof_nok});
+  supported_metrics.emplace("UL-NOF-OK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_ul_nof_ok});
+  supported_metrics.emplace("UL-NOF-NOK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_ul_nof_nok});
+  supported_metrics.emplace(
+      "DL-HARQ-SUCCESS-RATE",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_harq_success_rate});
+  supported_metrics.emplace(
+      "DL-HARQ-FAILURE-RATE",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_harq_failure_rate});
+  supported_metrics.emplace("PUSCH-CFO-HZ",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_cfo_hz});
+  supported_metrics.emplace("PUSCH-EPRE-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_epre_db});
+  supported_metrics.emplace("PUSCH-EVM",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_evm});
+  supported_metrics.emplace("PUSCH-TALIGN-TC",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_talign_tc});
+
   supported_metrics.emplace(
       "RRU.PrbAvailDl",
       e2sm_kpm_supported_metric_t{
@@ -372,6 +448,97 @@ bool e2sm_kpm_du_meas_provider_impl::get_rsrq(const asn1::e2sm::label_info_list_
   return meas_collected;
 }
 
+// Custom no-label metrics are reported as a real-valued mean over the scheduler UE snapshot. This preserves the
+// behavior of the original modified source while keeping the repeated getter implementations in one auditable block.
+#define DEFINE_MEAN_REAL_GETTER(NAME, VALUE_EXPRESSION)                                                               \
+  bool e2sm_kpm_du_meas_provider_impl::NAME(const asn1::e2sm::label_info_list_l,                                      \
+                                             const std::vector<asn1::e2sm::ue_id_c>&,                                  \
+                                             const std::optional<asn1::e2sm::cgi_c>,                                   \
+                                             std::vector<asn1::e2sm::meas_record_item_c>& items)                        \
+  {                                                                                                                    \
+    if (last_ue_metrics.empty()) {                                                                                     \
+      return handle_no_meas_data_available(                                                                            \
+          {}, items, asn1::e2sm::meas_record_item_c::types::options::no_value);                                       \
+    }                                                                                                                  \
+    double sum = 0.0;                                                                                                  \
+    for (const auto& metric : last_ue_metrics) {                                                                        \
+      sum += static_cast<double>(VALUE_EXPRESSION);                                                                     \
+    }                                                                                                                  \
+    asn1::e2sm::meas_record_item_c item;                                                                                \
+    item.set_real().value = sum / static_cast<double>(last_ue_metrics.size());                                         \
+    items.push_back(item);                                                                                              \
+    return true;                                                                                                       \
+  }
+
+DEFINE_MEAN_REAL_GETTER(get_pusch_snr_db, metric.pusch_snr_db)
+DEFINE_MEAN_REAL_GETTER(get_pucch_snr_db, metric.pucch_snr_db)
+DEFINE_MEAN_REAL_GETTER(get_pusch_rsrp_db, metric.pusch_rsrp_db)
+DEFINE_MEAN_REAL_GETTER(get_dl_brate_kbps, metric.dl_brate_kbps)
+DEFINE_MEAN_REAL_GETTER(get_ul_brate_kbps, metric.ul_brate_kbps)
+DEFINE_MEAN_REAL_GETTER(get_bsr, metric.bsr)
+DEFINE_MEAN_REAL_GETTER(get_sr_count, metric.sr_count)
+DEFINE_MEAN_REAL_GETTER(get_dl_bs, metric.dl_bs)
+DEFINE_MEAN_REAL_GETTER(get_avg_ce_delay_ms, metric.avg_ce_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_max_ce_delay_ms, metric.max_ce_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_avg_crc_delay_ms, metric.avg_crc_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_max_crc_delay_ms, metric.max_crc_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_avg_pusch_harq_delay_ms, metric.avg_pusch_harq_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_avg_pucch_harq_delay_ms, metric.avg_pucch_harq_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_dl_nof_ok, metric.dl_nof_ok)
+DEFINE_MEAN_REAL_GETTER(get_dl_nof_nok, metric.dl_nof_nok)
+DEFINE_MEAN_REAL_GETTER(get_ul_nof_ok, metric.ul_nof_ok)
+DEFINE_MEAN_REAL_GETTER(get_ul_nof_nok, metric.ul_nof_nok)
+DEFINE_MEAN_REAL_GETTER(get_pusch_cfo_hz, metric.cfo_Hz.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_pusch_epre_db, metric.epre_dB.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_pusch_evm, metric.evm.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_pusch_talign_tc, metric.t_align.has_value() ? metric.t_align->to_Tc() : 0.0)
+
+#undef DEFINE_MEAN_REAL_GETTER
+
+bool e2sm_kpm_du_meas_provider_impl::get_dl_harq_success_rate(
+    const asn1::e2sm::label_info_list_l,
+    const std::vector<asn1::e2sm::ue_id_c>&,
+    const std::optional<asn1::e2sm::cgi_c>,
+    std::vector<asn1::e2sm::meas_record_item_c>& items)
+{
+  if (last_ue_metrics.empty()) {
+    return handle_no_meas_data_available({}, items, asn1::e2sm::meas_record_item_c::types::options::no_value);
+  }
+  uint64_t nof_ok  = 0;
+  uint64_t nof_nok = 0;
+  for (const auto& metric : last_ue_metrics) {
+    nof_ok += metric.dl_nof_ok;
+    nof_nok += metric.dl_nof_nok;
+  }
+  const uint64_t total = nof_ok + nof_nok;
+  meas_record_item_c item;
+  item.set_real().value = total == 0 ? 0.0 : static_cast<double>(nof_ok) / static_cast<double>(total);
+  items.push_back(item);
+  return true;
+}
+
+bool e2sm_kpm_du_meas_provider_impl::get_dl_harq_failure_rate(
+    const asn1::e2sm::label_info_list_l,
+    const std::vector<asn1::e2sm::ue_id_c>&,
+    const std::optional<asn1::e2sm::cgi_c>,
+    std::vector<asn1::e2sm::meas_record_item_c>& items)
+{
+  if (last_ue_metrics.empty()) {
+    return handle_no_meas_data_available({}, items, asn1::e2sm::meas_record_item_c::types::options::no_value);
+  }
+  uint64_t nof_ok  = 0;
+  uint64_t nof_nok = 0;
+  for (const auto& metric : last_ue_metrics) {
+    nof_ok += metric.dl_nof_ok;
+    nof_nok += metric.dl_nof_nok;
+  }
+  const uint64_t total = nof_ok + nof_nok;
+  meas_record_item_c item;
+  item.set_real().value = total == 0 ? 0.0 : static_cast<double>(nof_nok) / static_cast<double>(total);
+  items.push_back(item);
+  return true;
+}
+
 bool e2sm_kpm_du_meas_provider_impl::get_prb_avail_dl(const asn1::e2sm::label_info_list_l          label_info_list,
                                                       const std::vector<asn1::e2sm::ue_id_c>&      ues,
                                                       const std::optional<asn1::e2sm::cgi_c>       cell_global_id,
diff --git a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
index f875ecd..21441e6 100644
--- a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
+++ b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
@@ -88,6 +88,30 @@ private:
   metric_meas_getter_func_t get_cqi;
   metric_meas_getter_func_t get_rsrp;
   metric_meas_getter_func_t get_rsrq;
+  metric_meas_getter_func_t get_pusch_snr_db;
+  metric_meas_getter_func_t get_pucch_snr_db;
+  metric_meas_getter_func_t get_pusch_rsrp_db;
+  metric_meas_getter_func_t get_dl_brate_kbps;
+  metric_meas_getter_func_t get_ul_brate_kbps;
+  metric_meas_getter_func_t get_bsr;
+  metric_meas_getter_func_t get_sr_count;
+  metric_meas_getter_func_t get_dl_bs;
+  metric_meas_getter_func_t get_avg_ce_delay_ms;
+  metric_meas_getter_func_t get_max_ce_delay_ms;
+  metric_meas_getter_func_t get_avg_crc_delay_ms;
+  metric_meas_getter_func_t get_max_crc_delay_ms;
+  metric_meas_getter_func_t get_avg_pusch_harq_delay_ms;
+  metric_meas_getter_func_t get_avg_pucch_harq_delay_ms;
+  metric_meas_getter_func_t get_dl_nof_ok;
+  metric_meas_getter_func_t get_dl_nof_nok;
+  metric_meas_getter_func_t get_ul_nof_ok;
+  metric_meas_getter_func_t get_ul_nof_nok;
+  metric_meas_getter_func_t get_dl_harq_success_rate;
+  metric_meas_getter_func_t get_dl_harq_failure_rate;
+  metric_meas_getter_func_t get_pusch_cfo_hz;
+  metric_meas_getter_func_t get_pusch_epre_db;
+  metric_meas_getter_func_t get_pusch_evm;
+  metric_meas_getter_func_t get_pusch_talign_tc;
   metric_meas_getter_func_t get_prb_avail_dl;
   metric_meas_getter_func_t get_prb_avail_ul;
   metric_meas_getter_func_t get_prb_used_dl;
diff --git a/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp b/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
index 8914cfd..84e0cef 100644
--- a/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
+++ b/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
@@ -137,6 +137,9 @@ void fapi_to_mac_indications_fastpath_translator::on_crc_indication(const fapi::
   pdu.ul_sinr_dB          = convert_fapi_to_mac_ul_sinr(msg.pdu.ul_sinr_metric);
   pdu.ul_rsrp_dBFS        = convert_fapi_to_mac_rsrp(msg.pdu.rsrp);
   pdu.time_advance_offset = msg.pdu.timing_advance_offset;
+  pdu.cfo_Hz              = msg.pdu.cfo_Hz;
+  pdu.epre_dB             = msg.pdu.epre_dB;
+  pdu.evm                 = msg.pdu.evm;
 
   if (OCUDU_UNLIKELY(logger.debug.enabled())) {
     logger.debug("Sector#{}: {}", sector_id, msg);
diff --git a/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp b/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
index 743d4c4..b43975c 100644
--- a/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
+++ b/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
@@ -269,6 +269,11 @@ void phy_to_fapi_results_event_fastpath_translator::notify_crc_indication(const
                   rsrp,
                   false);
 
+  // Carry OCUDU-internal PHY measurements alongside the standard CRC indication fields.
+  msg.pdu.cfo_Hz  = result.csi.get_cfo_Hz();
+  msg.pdu.epre_dB = result.csi.get_epre_dB();
+  msg.pdu.evm     = result.csi.get_total_evm();
+
   p7_notifier->on_crc_indication(msg);
 }
 
diff --git a/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp b/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
index 9c1fe25..5e06534 100644
--- a/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
+++ b/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
@@ -379,6 +379,9 @@ void ocudu_scheduler_adapter::cell_handler::handle_crc(const mac_crc_indication_
     pdu.ul_sinr_dB                 = mac_pdu.ul_sinr_dB;
     pdu.ul_rsrp_dBFS               = mac_pdu.ul_rsrp_dBFS;
     pdu.time_advance_offset        = mac_pdu.time_advance_offset;
+    pdu.cfo_Hz                     = mac_pdu.cfo_Hz;
+    pdu.epre_dB                    = mac_pdu.epre_dB;
+    pdu.evm                        = mac_pdu.evm;
   }
 
   // Forward CRC indication to the scheduler.
diff --git a/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h b/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
index 2dec51b..15887d7 100644
--- a/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
+++ b/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
@@ -118,6 +118,10 @@ private:
     float evm     = sch_result.csi.get_total_evm().value_or(invalid_sinr_and_evm);
     bool  crc_ok  = sch_result.data.tb_crc_ok;
 
+    std::optional<float>         cfo_Hz  = sch_result.csi.get_cfo_Hz();
+    std::optional<float>         epre_dB = sch_result.csi.get_epre_dB();
+    std::optional<phy_time_unit> t_align = sch_result.csi.get_time_alignment();
+
     metric_notifier.on_new_metric({.slot              = pdu.slot,
                                    .tbs               = units::bytes(data.size()),
                                    .crc_ok            = crc_ok,
@@ -126,7 +130,10 @@ private:
                                    .elapsed_uci       = elapsed_uci,
                                    .cpu_time_usage_ns = cpu_time_usage_ns.load(std::memory_order_relaxed),
                                    .sinr_dB           = sinr_dB,
-                                   .evm               = evm});
+                                   .evm               = evm,
+                                   .cfo_Hz            = cfo_Hz,
+                                   .epre_dB           = epre_dB,
+                                   .t_align           = t_align});
 
     // Notify the completion of the PUSCH processing. From now on, the processor might become available.
     pusch_processor_result_notifier* current_proc_notifier = std::exchange(notifier, nullptr);
diff --git a/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h b/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
index 8a8d211..5df3ace 100644
--- a/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
+++ b/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
@@ -101,6 +101,19 @@ public:
   /// Gets EVM as a result of channel estimation.
   float get_ch_est_evm() const { return ch_est_evm.load(std::memory_order_relaxed); }
 
+  /// Gets CFO in hertz as a result of channel estimation.
+  float get_ch_est_cfo_Hz() const { return ch_est_cfo_Hz.load(std::memory_order_relaxed); }
+
+  /// Gets EPRE in decibels as a result of channel estimation.
+  float get_ch_est_epre_dB() const { return ch_est_epre_dB.load(std::memory_order_relaxed); }
+
+  /// Gets time alignment as a result of channel estimation.
+  std::optional<phy_time_unit> get_ch_est_time_alignment() const
+  {
+    int64_t tc = ch_est_t_align_tc.load(std::memory_order_relaxed);
+    return tc == invalid_t_align_tc ? std::nullopt : std::make_optional(phy_time_unit::from_units_of_Tc(tc));
+  }
+
   double get_decoding_bler() const
   {
     return count.load(std::memory_order_relaxed) ? static_cast<double>(count.load(std::memory_order_relaxed) -
@@ -125,6 +138,9 @@ public:
     packed_max_data_latency_ns.store(default_packed_max_latency_ns, std::memory_order_relaxed);
     min_uci_latency_ns.store(UINT64_MAX, std::memory_order_relaxed);
     max_uci_latency_ns.store(0, std::memory_order_relaxed);
+    ch_est_cfo_Hz.store(std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed);
+    ch_est_epre_dB.store(std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed);
+    ch_est_t_align_tc.store(invalid_t_align_tc, std::memory_order_relaxed);
   }
 
 private:
@@ -132,6 +148,7 @@ private:
       pack_slot_and_duration({}, std::numeric_limits<uint32_t>::max());
   static constexpr uint64_t default_packed_max_latency_ns =
       pack_slot_and_duration({}, std::numeric_limits<uint32_t>::min());
+  static constexpr int64_t invalid_t_align_tc = std::numeric_limits<int64_t>::min();
 
   // See interface for documentation.
   void on_new_metric(const pusch_processor_metrics& metrics) override
@@ -160,6 +177,12 @@ private:
     // Save last channel estimation metrics.
     ch_est_sinr_db.store(metrics.sinr_dB, std::memory_order_relaxed);
     ch_est_evm.store(metrics.evm, std::memory_order_relaxed);
+    ch_est_cfo_Hz.store(metrics.cfo_Hz.value_or(std::numeric_limits<float>::quiet_NaN()),
+                        std::memory_order_relaxed);
+    ch_est_epre_dB.store(metrics.epre_dB.value_or(std::numeric_limits<float>::quiet_NaN()),
+                         std::memory_order_relaxed);
+    ch_est_t_align_tc.store(metrics.t_align.has_value() ? metrics.t_align->to_Tc() : invalid_t_align_tc,
+                            std::memory_order_relaxed);
   }
 
   std::atomic<uint64_t> sum_tbs                    = {};
@@ -177,6 +200,9 @@ private:
   std::atomic<uint64_t> packed_max_data_latency_ns = default_packed_max_latency_ns;
   std::atomic<uint64_t> min_uci_latency_ns         = UINT64_MAX;
   std::atomic<uint64_t> max_uci_latency_ns         = 0;
+  std::atomic<float>    ch_est_cfo_Hz              = std::numeric_limits<float>::quiet_NaN();
+  std::atomic<float>    ch_est_epre_dB             = std::numeric_limits<float>::quiet_NaN();
+  std::atomic<int64_t>  ch_est_t_align_tc          = invalid_t_align_tc;
 };
 
 } // namespace ocudu
diff --git a/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp b/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
index ee36bc5..0114fe9 100644
--- a/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
+++ b/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
@@ -113,6 +113,9 @@ void upper_phy_pusch_metrics_collector::collect_metrics(upper_phy_pusch_metrics&
   metrics.pusch_proc_metrics.cpu_usage_us         = pusch_processor_aggregator.get_cpu_usage_us();
   metrics.pusch_proc_metrics.sinr_dB              = pusch_processor_aggregator.get_ch_est_sinr();
   metrics.pusch_proc_metrics.evm                  = pusch_processor_aggregator.get_ch_est_evm();
+  metrics.pusch_proc_metrics.cfo_Hz               = pusch_processor_aggregator.get_ch_est_cfo_Hz();
+  metrics.pusch_proc_metrics.epre_dB              = pusch_processor_aggregator.get_ch_est_epre_dB();
+  metrics.pusch_proc_metrics.t_align              = pusch_processor_aggregator.get_ch_est_time_alignment();
   metrics.pusch_proc_metrics.decoding_bler        = pusch_processor_aggregator.get_decoding_bler();
   pusch_processor_aggregator.reset();
 }
diff --git a/lib/phy/upper/upper_phy_factories.cpp b/lib/phy/upper/upper_phy_factories.cpp
index 17d68df..bb9bd61 100644
--- a/lib/phy/upper/upper_phy_factories.cpp
+++ b/lib/phy/upper/upper_phy_factories.cpp
@@ -781,9 +781,8 @@ create_ul_processor_factory(const upper_phy_factory_configuration& config,
       create_uci_decoder_factory_generic(short_block_det_factory, polar_dec_factory, crc_calc_factory);
   report_fatal_error_if_not(uci_dec_factory, "Invalid UCI decoder factory.");
 
-  // Enable EVM calculation if PUSCH SINR is obtained from EVM or if it is logged by the PHY.
-  bool enable_evm = (config.pusch_sinr_calc_method == channel_state_information::sinr_type::evm) ||
-                    (config.log_level == ocudulog::basic_levels::debug);
+  // EVM is exported to the scheduler and E2SM-KPM path, so it must be calculated at every log level.
+  bool enable_evm = true;
 
   // Enable post-equalization SINR if selected as PUSCH SINR method or if it is logged by the PHY.
   bool enable_eq_sinr = (config.pusch_sinr_calc_method == channel_state_information::sinr_type::post_equalization) ||
diff --git a/lib/scheduler/logging/scheduler_metrics_handler.cpp b/lib/scheduler/logging/scheduler_metrics_handler.cpp
index 1ecce04..f95c282 100644
--- a/lib/scheduler/logging/scheduler_metrics_handler.cpp
+++ b/lib/scheduler/logging/scheduler_metrics_handler.cpp
@@ -160,6 +160,18 @@ void cell_metrics_handler::handle_crc_indication(slot_point                   sl
       ++u.data.nof_pusch_rsrp_reports;
       u.data.sum_pusch_rsrp += crc_pdu.ul_rsrp_dBFS.value();
     }
+    if (crc_pdu.cfo_Hz.has_value()) {
+      u.data.cfo_Hz = crc_pdu.cfo_Hz;
+    }
+    if (crc_pdu.epre_dB.has_value()) {
+      u.data.epre_dB = crc_pdu.epre_dB;
+    }
+    if (crc_pdu.evm.has_value()) {
+      u.data.evm = crc_pdu.evm;
+    }
+    if (crc_pdu.time_advance_offset.has_value()) {
+      u.data.t_align = crc_pdu.time_advance_offset;
+    }
     if (crc_pdu.tb_crc_success) {
       u.data.sum_ul_tb_bytes += tbs.value();
     }
@@ -607,6 +619,10 @@ cell_metrics_handler::ue_metric_context::compute_report(std::chrono::millisecond
   ret.pusch_snr_db        = data.nof_pusch_snr_reports > 0 ? data.sum_pusch_snrs / data.nof_pusch_snr_reports : 0;
   ret.pusch_rsrp_db       = data.nof_pusch_rsrp_reports > 0 ? data.sum_pusch_rsrp / data.nof_pusch_rsrp_reports
                                                             : -std::numeric_limits<float>::infinity();
+  ret.cfo_Hz              = data.cfo_Hz;
+  ret.epre_dB             = data.epre_dB;
+  ret.evm                 = data.evm;
+  ret.t_align             = data.t_align;
   ret.ul_ri_stats         = data.ul_ri;
   ret.pucch_snr_db        = data.nof_pucch_snr_reports > 0 ? data.sum_pucch_snrs / data.nof_pucch_snr_reports : 0;
   ret.last_dl_olla        = last_dl_olla;
diff --git a/lib/scheduler/logging/scheduler_metrics_handler.h b/lib/scheduler/logging/scheduler_metrics_handler.h
index 3b048d9..ff080e2 100644
--- a/lib/scheduler/logging/scheduler_metrics_handler.h
+++ b/lib/scheduler/logging/scheduler_metrics_handler.h
@@ -89,6 +89,11 @@ class cell_metrics_handler final : public sched_metrics_ue_configurator
       sample_statistics<unsigned> dl_ri;
       /// UL RI statistics over the metrics report interval.
       sample_statistics<unsigned> ul_ri;
+      /// Last PUSCH PHY measurements observed in the report interval.
+      std::optional<float>         cfo_Hz;
+      std::optional<float>         epre_dB;
+      std::optional<float>         evm;
+      std::optional<phy_time_unit> t_align;
     };
 
     // This user provided constructor is added here to fix a Clang compilation error related to the use of nested types
OCUDU_PHY_METRICS_PATCH

cat >"$CURRENT_PATCH" <<'OCUDU_2610_PATCH'
diff --git a/apps/helpers/metrics/json_generators/o_du_low.cpp b/apps/helpers/metrics/json_generators/o_du_low.cpp
--- a/apps/helpers/metrics/json_generators/o_du_low.cpp
+++ b/apps/helpers/metrics/json_generators/o_du_low.cpp
@@ -7,6 +7,7 @@
 #include "apps/helpers/metrics/helpers.h"
 #include "generator_helpers.h"
 #include "ocudu/du/du_low/o_du_low_metrics.h"
+#include <limits>
 
 using namespace ocudu;
 using namespace app_helpers;
@@ -243,6 +244,12 @@
   json["evm"]     = validate_fp_value(metrics.evm);
   json["sinr_db"] = validate_fp_value(metrics.sinr_dB);
 
+  json["cfo_hz"]  = validate_fp_value(metrics.cfo_Hz.value_or(std::numeric_limits<float>::quiet_NaN()));
+  json["epre_db"] = validate_fp_value(metrics.epre_dB.value_or(std::numeric_limits<float>::quiet_NaN()));
+  if (metrics.t_align.has_value()) {
+    json["time_alignment_tc"] = metrics.t_align->to_Tc();
+  }
+
   return json;
 }
 
diff --git a/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp b/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
--- a/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
+++ b/apps/units/flexible_o_du/split_helpers/metrics/consumers/o_du_low_metrics_consumers.cpp
@@ -10,6 +10,7 @@
 #include "apps/services/remote_control/remote_server_metrics_gateway.h"
 #include "ocudu/du/du_low/o_du_low_metrics.h"
 #include "ocudu/support/format/fmt_to_c_str.h"
+#include <limits>
 
 using namespace ocudu;
 using namespace app_helpers;
@@ -274,6 +275,19 @@
   fmt::format_to(std::back_inserter(buffer), "     |-> UL-SCH Demux: {:.2f} %\n", ulsch_demux_percent);
   fmt::format_to(
       std::back_inserter(buffer), "     |------> Decoder: {:.2f} % (multi-threaded)\n", pusch_wait_time_percent);
+
+  fmt::format_to(std::back_inserter(buffer),
+                 "{:<25} bler={:.2f}, evm={:.2f}, sinr={:.2f} dB, cfo={:.2f} Hz, epre={:.2f} dB\n",
+                 "  Algo efficiency:",
+                 validate_fp_value(pusch_proc.decoding_bler),
+                 validate_fp_value(pusch_proc.evm),
+                 validate_fp_value(pusch_proc.sinr_dB),
+                 validate_fp_value(pusch_proc.cfo_Hz.value_or(std::numeric_limits<float>::quiet_NaN())),
+                 validate_fp_value(pusch_proc.epre_dB.value_or(std::numeric_limits<float>::quiet_NaN())));
+  if (pusch_proc.t_align.has_value()) {
+    fmt::format_to(
+        std::back_inserter(buffer), " time_alignment_s={:.9f}\n", pusch_proc.t_align->to_seconds<double>());
+  }
 
   // CPU consumption.
   double metric_period_us   = static_cast<double>(upper_metrics.metrics_period.count());
diff --git a/include/ocudu/fapi/p7/messages/crc_indication.h b/include/ocudu/fapi/p7/messages/crc_indication.h
--- a/include/ocudu/fapi/p7/messages/crc_indication.h
+++ b/include/ocudu/fapi/p7/messages/crc_indication.h
@@ -25,6 +25,12 @@
   std::optional<phy_time_unit>   timing_advance_offset;
   std::optional<fapi_power_unit> rssi;
   std::optional<fapi_power_unit> rsrp;
+  /// PUSCH carrier frequency offset in hertz.
+  std::optional<float> cfo_Hz;
+  /// PUSCH energy per resource element in decibels.
+  std::optional<float> epre_dB;
+  /// PUSCH error vector magnitude.
+  std::optional<float> evm;
 };
 
 /// CRC indication message.
diff --git a/include/ocudu/mac/mac_cell_control_information_handler.h b/include/ocudu/mac/mac_cell_control_information_handler.h
--- a/include/ocudu/mac/mac_cell_control_information_handler.h
+++ b/include/ocudu/mac/mac_cell_control_information_handler.h
@@ -32,6 +32,12 @@
   std::optional<float> ul_sinr_dB;
   /// PUSCH RSRP value in dBFS.
   std::optional<float> ul_rsrp_dBFS;
+  /// PUSCH carrier frequency offset in hertz.
+  std::optional<float> cfo_Hz;
+  /// PUSCH energy per resource element in decibels.
+  std::optional<float> epre_dB;
+  /// PUSCH error vector magnitude.
+  std::optional<float> evm;
   /// Time alignment.
   std::optional<phy_time_unit> time_advance_offset;
   /// Index of the RA preamble that originated this PDU, set only for MsgA PUSCH receptions.
diff --git a/include/ocudu/phy/metrics/phy_metrics_reports.h b/include/ocudu/phy/metrics/phy_metrics_reports.h
--- a/include/ocudu/phy/metrics/phy_metrics_reports.h
+++ b/include/ocudu/phy/metrics/phy_metrics_reports.h
@@ -7,6 +7,7 @@
 
 #include "ocudu/phy/upper/channel_coding/crc_calculator.h"
 #include "ocudu/ran/sch/modulation_scheme.h"
+#include "ocudu/ran/phy_time_unit.h"
 #include "ocudu/ran/slot_point.h"
 #include "ocudu/support/resource_usage/resource_usage_utils.h"
 #include "ocudu/support/units.h"
@@ -90,6 +91,12 @@
   float sinr_dB;
   /// EVM value extracted from channel estimator.
   float evm;
+  /// Carrier frequency offset in hertz extracted from the channel estimator.
+  std::optional<float> cfo_Hz;
+  /// Energy per resource element in decibels extracted from the channel estimator.
+  std::optional<float> epre_dB;
+  /// Time alignment extracted from the channel estimator.
+  std::optional<phy_time_unit> t_align;
 };
 
 /// Collects scrambling metrics for PDSCH and PUSCH.
diff --git a/include/ocudu/phy/upper/upper_phy_metrics.h b/include/ocudu/phy/upper/upper_phy_metrics.h
--- a/include/ocudu/phy/upper/upper_phy_metrics.h
+++ b/include/ocudu/phy/upper/upper_phy_metrics.h
@@ -5,8 +5,10 @@
 
 #pragma once
 
+#include "ocudu/ran/phy_time_unit.h"
 #include "ocudu/ran/slot_point.h"
 #include <chrono>
+#include <optional>
 #include <utility>
 
 namespace ocudu {
@@ -241,6 +243,12 @@
     float sinr_dB;
     /// EVM value extracted from channel estimator.
     float evm;
+    /// Carrier frequency offset in hertz extracted from the channel estimator.
+    std::optional<float> cfo_Hz;
+    /// Energy per resource element in decibels extracted from the channel estimator.
+    std::optional<float> epre_dB;
+    /// Time alignment extracted from the channel estimator.
+    std::optional<phy_time_unit> t_align;
     /// Decoding BLER.
     double decoding_bler;
   };
diff --git a/include/ocudu/scheduler/scheduler_feedback_handler.h b/include/ocudu/scheduler/scheduler_feedback_handler.h
--- a/include/ocudu/scheduler/scheduler_feedback_handler.h
+++ b/include/ocudu/scheduler/scheduler_feedback_handler.h
@@ -61,6 +61,12 @@
   std::optional<phy_time_unit> time_advance_offset;
   /// Index of the RA preamble that originated this PDU, set only for MsgA PUSCH receptions.
   std::optional<uint8_t> rapid;
+  /// PUSCH carrier frequency offset in hertz.
+  std::optional<float> cfo_Hz;
+  /// PUSCH energy per resource element in decibels.
+  std::optional<float> epre_dB;
+  /// PUSCH error vector magnitude.
+  std::optional<float> evm;
 };
 
 /// UL HARQ CRC indication for a given UE PDU.
diff --git a/include/ocudu/scheduler/scheduler_metrics.h b/include/ocudu/scheduler/scheduler_metrics.h
--- a/include/ocudu/scheduler/scheduler_metrics.h
+++ b/include/ocudu/scheduler/scheduler_metrics.h
@@ -6,6 +6,7 @@
 #pragma once
 
 #include "ocudu/ran/du_types.h"
+#include "ocudu/ran/phy_time_unit.h"
 #include "ocudu/ran/pci.h"
 #include "ocudu/ran/rnti.h"
 #include "ocudu/ran/sch/sch_mcs.h"
@@ -45,6 +46,14 @@
   float pusch_rsrp_db;
   /// SNR in dB estimated for the PUCCH.
   float pucch_snr_db;
+  /// Last PUSCH carrier frequency offset in hertz observed in the reporting interval.
+  std::optional<float> cfo_Hz;
+  /// Last PUSCH energy per resource element in decibels observed in the reporting interval.
+  std::optional<float> epre_dB;
+  /// Last PUSCH error vector magnitude observed in the reporting interval.
+  std::optional<float> evm;
+  /// Last PUSCH time alignment observed in the reporting interval.
+  std::optional<phy_time_unit> t_align;
   /// Average MCS index used for UL grants.
   sch_mcs_index ul_mcs;
   /// Number of RBs used for PUSCH.
diff --git a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
--- a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
+++ b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.cpp
@@ -19,6 +19,82 @@
       "RSRP", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_rsrp});
   supported_metrics.emplace(
       "RSRQ", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_rsrq});
+
+  // Local scheduler and PUSCH measurements exposed to the RIC through E2SM-KPM.
+  supported_metrics.emplace("PUSCH-SNR-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_snr_db});
+  supported_metrics.emplace("PUCCH-SNR-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pucch_snr_db});
+  supported_metrics.emplace("PUSCH-RSRP-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_rsrp_db});
+  supported_metrics.emplace("DL-BRATE-KBPS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_brate_kbps});
+  supported_metrics.emplace("UL-BRATE-KBPS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_ul_brate_kbps});
+  supported_metrics.emplace(
+      "BSR", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_bsr});
+  supported_metrics.emplace("SR-COUNT",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_sr_count});
+  supported_metrics.emplace(
+      "DL-BS", e2sm_kpm_supported_metric_t{NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_bs});
+  supported_metrics.emplace("AVG-CE-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_ce_delay_ms});
+  supported_metrics.emplace("MAX-CE-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_max_ce_delay_ms});
+  supported_metrics.emplace("AVG-CRC-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_crc_delay_ms});
+  supported_metrics.emplace("MAX-CRC-DELAY-MS",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_max_crc_delay_ms});
+  supported_metrics.emplace(
+      "AVG-PUSCH-HARQ-DELAY-MS",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_pusch_harq_delay_ms});
+  supported_metrics.emplace(
+      "AVG-PUCCH-HARQ-DELAY-MS",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_avg_pucch_harq_delay_ms});
+  supported_metrics.emplace("DL-NOF-OK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_nof_ok});
+  supported_metrics.emplace("DL-NOF-NOK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_nof_nok});
+  supported_metrics.emplace("UL-NOF-OK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_ul_nof_ok});
+  supported_metrics.emplace("UL-NOF-NOK",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_ul_nof_nok});
+  supported_metrics.emplace(
+      "DL-HARQ-SUCCESS-RATE",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_harq_success_rate});
+  supported_metrics.emplace(
+      "DL-HARQ-FAILURE-RATE",
+      e2sm_kpm_supported_metric_t{
+          NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_dl_harq_failure_rate});
+  supported_metrics.emplace("PUSCH-CFO-HZ",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_cfo_hz});
+  supported_metrics.emplace("PUSCH-EPRE-DB",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_epre_db});
+  supported_metrics.emplace("PUSCH-EVM",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_evm});
+  supported_metrics.emplace("PUSCH-TALIGN-TC",
+                            e2sm_kpm_supported_metric_t{
+                                NO_LABEL, UNKNOWN_LEVEL, false, &e2sm_kpm_du_meas_provider_impl::get_pusch_talign_tc});
 
   supported_metrics.emplace(
       "RRU.PrbAvailDl",
@@ -371,6 +447,97 @@
   meas_collected = true;
 
   return meas_collected;
+}
+
+// Custom no-label metrics are reported as a real-valued mean over the scheduler UE snapshot. This preserves the
+// behavior of the original modified source while keeping the repeated getter implementations in one auditable block.
+#define DEFINE_MEAN_REAL_GETTER(NAME, VALUE_EXPRESSION)                                                               \
+  bool e2sm_kpm_du_meas_provider_impl::NAME(const asn1::e2sm::label_info_list_l,                                      \
+                                             const std::vector<asn1::e2sm::ue_id_c>&,                                  \
+                                             const std::optional<asn1::e2sm::cgi_c>,                                   \
+                                             std::vector<asn1::e2sm::meas_record_item_c>& items)                        \
+  {                                                                                                                    \
+    if (last_ue_metrics.empty()) {                                                                                     \
+      return handle_no_meas_data_available(                                                                            \
+          {}, items, asn1::e2sm::meas_record_item_c::types::options::no_value);                                       \
+    }                                                                                                                  \
+    double sum = 0.0;                                                                                                  \
+    for (const auto& metric : last_ue_metrics) {                                                                        \
+      sum += static_cast<double>(VALUE_EXPRESSION);                                                                     \
+    }                                                                                                                  \
+    asn1::e2sm::meas_record_item_c item;                                                                                \
+    item.set_real().value = sum / static_cast<double>(last_ue_metrics.size());                                         \
+    items.push_back(item);                                                                                              \
+    return true;                                                                                                       \
+  }
+
+DEFINE_MEAN_REAL_GETTER(get_pusch_snr_db, metric.pusch_snr_db)
+DEFINE_MEAN_REAL_GETTER(get_pucch_snr_db, metric.pucch_snr_db)
+DEFINE_MEAN_REAL_GETTER(get_pusch_rsrp_db, metric.pusch_rsrp_db)
+DEFINE_MEAN_REAL_GETTER(get_dl_brate_kbps, metric.dl_brate_kbps)
+DEFINE_MEAN_REAL_GETTER(get_ul_brate_kbps, metric.ul_brate_kbps)
+DEFINE_MEAN_REAL_GETTER(get_bsr, metric.bsr)
+DEFINE_MEAN_REAL_GETTER(get_sr_count, metric.sr_count)
+DEFINE_MEAN_REAL_GETTER(get_dl_bs, metric.dl_bs)
+DEFINE_MEAN_REAL_GETTER(get_avg_ce_delay_ms, metric.avg_ce_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_max_ce_delay_ms, metric.max_ce_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_avg_crc_delay_ms, metric.avg_crc_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_max_crc_delay_ms, metric.max_crc_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_avg_pusch_harq_delay_ms, metric.avg_pusch_harq_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_avg_pucch_harq_delay_ms, metric.avg_pucch_harq_delay_ms.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_dl_nof_ok, metric.dl_nof_ok)
+DEFINE_MEAN_REAL_GETTER(get_dl_nof_nok, metric.dl_nof_nok)
+DEFINE_MEAN_REAL_GETTER(get_ul_nof_ok, metric.ul_nof_ok)
+DEFINE_MEAN_REAL_GETTER(get_ul_nof_nok, metric.ul_nof_nok)
+DEFINE_MEAN_REAL_GETTER(get_pusch_cfo_hz, metric.cfo_Hz.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_pusch_epre_db, metric.epre_dB.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_pusch_evm, metric.evm.value_or(0.0f))
+DEFINE_MEAN_REAL_GETTER(get_pusch_talign_tc, metric.t_align.has_value() ? metric.t_align->to_Tc() : 0.0)
+
+#undef DEFINE_MEAN_REAL_GETTER
+
+bool e2sm_kpm_du_meas_provider_impl::get_dl_harq_success_rate(
+    const asn1::e2sm::label_info_list_l,
+    const std::vector<asn1::e2sm::ue_id_c>&,
+    const std::optional<asn1::e2sm::cgi_c>,
+    std::vector<asn1::e2sm::meas_record_item_c>& items)
+{
+  if (last_ue_metrics.empty()) {
+    return handle_no_meas_data_available({}, items, asn1::e2sm::meas_record_item_c::types::options::no_value);
+  }
+  uint64_t nof_ok  = 0;
+  uint64_t nof_nok = 0;
+  for (const auto& metric : last_ue_metrics) {
+    nof_ok += metric.dl_nof_ok;
+    nof_nok += metric.dl_nof_nok;
+  }
+  const uint64_t total = nof_ok + nof_nok;
+  meas_record_item_c item;
+  item.set_real().value = total == 0 ? 0.0 : static_cast<double>(nof_ok) / static_cast<double>(total);
+  items.push_back(item);
+  return true;
+}
+
+bool e2sm_kpm_du_meas_provider_impl::get_dl_harq_failure_rate(
+    const asn1::e2sm::label_info_list_l,
+    const std::vector<asn1::e2sm::ue_id_c>&,
+    const std::optional<asn1::e2sm::cgi_c>,
+    std::vector<asn1::e2sm::meas_record_item_c>& items)
+{
+  if (last_ue_metrics.empty()) {
+    return handle_no_meas_data_available({}, items, asn1::e2sm::meas_record_item_c::types::options::no_value);
+  }
+  uint64_t nof_ok  = 0;
+  uint64_t nof_nok = 0;
+  for (const auto& metric : last_ue_metrics) {
+    nof_ok += metric.dl_nof_ok;
+    nof_nok += metric.dl_nof_nok;
+  }
+  const uint64_t total = nof_ok + nof_nok;
+  meas_record_item_c item;
+  item.set_real().value = total == 0 ? 0.0 : static_cast<double>(nof_nok) / static_cast<double>(total);
+  items.push_back(item);
+  return true;
 }
 
 bool e2sm_kpm_du_meas_provider_impl::get_prb_avail_dl(const asn1::e2sm::label_info_list_l          label_info_list,
diff --git a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
--- a/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
+++ b/lib/e2/e2sm/e2sm_kpm/e2sm_kpm_du_meas_provider_impl.h
@@ -89,6 +89,30 @@
   metric_meas_getter_func_t get_cqi;
   metric_meas_getter_func_t get_rsrp;
   metric_meas_getter_func_t get_rsrq;
+  metric_meas_getter_func_t get_pusch_snr_db;
+  metric_meas_getter_func_t get_pucch_snr_db;
+  metric_meas_getter_func_t get_pusch_rsrp_db;
+  metric_meas_getter_func_t get_dl_brate_kbps;
+  metric_meas_getter_func_t get_ul_brate_kbps;
+  metric_meas_getter_func_t get_bsr;
+  metric_meas_getter_func_t get_sr_count;
+  metric_meas_getter_func_t get_dl_bs;
+  metric_meas_getter_func_t get_avg_ce_delay_ms;
+  metric_meas_getter_func_t get_max_ce_delay_ms;
+  metric_meas_getter_func_t get_avg_crc_delay_ms;
+  metric_meas_getter_func_t get_max_crc_delay_ms;
+  metric_meas_getter_func_t get_avg_pusch_harq_delay_ms;
+  metric_meas_getter_func_t get_avg_pucch_harq_delay_ms;
+  metric_meas_getter_func_t get_dl_nof_ok;
+  metric_meas_getter_func_t get_dl_nof_nok;
+  metric_meas_getter_func_t get_ul_nof_ok;
+  metric_meas_getter_func_t get_ul_nof_nok;
+  metric_meas_getter_func_t get_dl_harq_success_rate;
+  metric_meas_getter_func_t get_dl_harq_failure_rate;
+  metric_meas_getter_func_t get_pusch_cfo_hz;
+  metric_meas_getter_func_t get_pusch_epre_db;
+  metric_meas_getter_func_t get_pusch_evm;
+  metric_meas_getter_func_t get_pusch_talign_tc;
   metric_meas_getter_func_t get_prb_avail_dl;
   metric_meas_getter_func_t get_prb_avail_ul;
   metric_meas_getter_func_t get_prb_used_dl;
diff --git a/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp b/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
--- a/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
+++ b/lib/fapi_adaptor/mac/p7/fapi_to_mac_indications_fastpath_translator.cpp
@@ -120,6 +120,9 @@
   pdu.ul_sinr_dB          = msg.pdu.ul_sinr_metric_dB;
   pdu.ul_rsrp_dBFS        = to_dBFS(msg.pdu.rsrp);
   pdu.time_advance_offset = msg.pdu.timing_advance_offset;
+  pdu.cfo_Hz              = msg.pdu.cfo_Hz;
+  pdu.epre_dB             = msg.pdu.epre_dB;
+  pdu.evm                 = msg.pdu.evm;
 
   if (OCUDU_UNLIKELY(logger.debug.enabled())) {
     logger.debug("Sector#{}: {}", sector_id, msg);
diff --git a/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp b/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
--- a/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
+++ b/lib/fapi_adaptor/phy/p7/phy_to_fapi_results_event_fastpath_translator.cpp
@@ -257,6 +257,11 @@
   if (result.n_rapid.has_value()) {
     builder.set_rapid_parameter(*result.n_rapid);
   }
+
+  // Carry OCUDU-internal PHY measurements alongside the standard CRC indication fields.
+  msg.pdu.cfo_Hz  = result.csi.get_cfo_Hz();
+  msg.pdu.epre_dB = result.csi.get_epre_dB();
+  msg.pdu.evm     = result.csi.get_total_evm();
 
   p7_notifier->on_crc_indication(msg);
 }
diff --git a/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp b/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
--- a/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
+++ b/lib/mac/mac_sched/ocudu_scheduler_adapter.cpp
@@ -412,6 +412,9 @@
     pdu.ul_sinr_dB                 = mac_pdu.ul_sinr_dB;
     pdu.ul_rsrp_dBFS               = mac_pdu.ul_rsrp_dBFS;
     pdu.time_advance_offset        = mac_pdu.time_advance_offset;
+    pdu.cfo_Hz                     = mac_pdu.cfo_Hz;
+    pdu.epre_dB                    = mac_pdu.epre_dB;
+    pdu.evm                        = mac_pdu.evm;
   }
 
   // Forward CRC indication to the scheduler.
diff --git a/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h b/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
--- a/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
+++ b/lib/phy/metrics/phy_metrics_pusch_processor_decorator.h
@@ -119,6 +119,10 @@
     float evm     = sch_result.csi.get_total_evm().value_or(invalid_sinr_and_evm);
     bool  crc_ok  = sch_result.data.tb_crc_ok;
 
+    std::optional<float>         cfo_Hz  = sch_result.csi.get_cfo_Hz();
+    std::optional<float>         epre_dB = sch_result.csi.get_epre_dB();
+    std::optional<phy_time_unit> t_align = sch_result.csi.get_time_alignment();
+
     metric_notifier.on_new_metric({.slot              = pdu.slot,
                                    .tbs               = units::bytes(data.size()),
                                    .crc_ok            = crc_ok,
@@ -127,7 +131,10 @@
                                    .elapsed_uci       = elapsed_uci,
                                    .cpu_time_usage_ns = cpu_time_usage_ns.load(std::memory_order_relaxed),
                                    .sinr_dB           = sinr_dB,
-                                   .evm               = evm});
+                                   .evm               = evm,
+                                   .cfo_Hz            = cfo_Hz,
+                                   .epre_dB           = epre_dB,
+                                   .t_align           = t_align});
 
     // Notify the completion of the PUSCH processing. From now on, the processor might become available.
     pusch_processor_result_notifier* current_proc_notifier = std::exchange(notifier, nullptr);
diff --git a/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h b/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
--- a/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
+++ b/lib/phy/upper/metrics/aggregators/pusch_processor_metrics_aggregator.h
@@ -101,6 +101,19 @@
 
   /// Gets EVM as a result of channel estimation.
   float get_ch_est_evm() const { return ch_est_evm.load(std::memory_order_relaxed); }
+
+  /// Gets CFO in hertz as a result of channel estimation.
+  float get_ch_est_cfo_Hz() const { return ch_est_cfo_Hz.load(std::memory_order_relaxed); }
+
+  /// Gets EPRE in decibels as a result of channel estimation.
+  float get_ch_est_epre_dB() const { return ch_est_epre_dB.load(std::memory_order_relaxed); }
+
+  /// Gets time alignment as a result of channel estimation.
+  std::optional<phy_time_unit> get_ch_est_time_alignment() const
+  {
+    int64_t tc = ch_est_t_align_tc.load(std::memory_order_relaxed);
+    return tc == invalid_t_align_tc ? std::nullopt : std::make_optional(phy_time_unit::from_units_of_Tc(tc));
+  }
 
   double get_decoding_bler() const
   {
@@ -126,6 +139,9 @@
     packed_max_data_latency_ns.store(default_packed_max_latency_ns, std::memory_order_relaxed);
     min_uci_latency_ns.store(UINT64_MAX, std::memory_order_relaxed);
     max_uci_latency_ns.store(0, std::memory_order_relaxed);
+    ch_est_cfo_Hz.store(std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed);
+    ch_est_epre_dB.store(std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed);
+    ch_est_t_align_tc.store(invalid_t_align_tc, std::memory_order_relaxed);
   }
 
 private:
@@ -133,6 +149,7 @@
       pack_slot_and_duration({}, std::numeric_limits<uint32_t>::max());
   static constexpr uint64_t default_packed_max_latency_ns =
       pack_slot_and_duration({}, std::numeric_limits<uint32_t>::min());
+  static constexpr int64_t invalid_t_align_tc = std::numeric_limits<int64_t>::min();
 
   // See interface for documentation.
   void on_new_metric(const pusch_processor_metrics& metrics) override
@@ -161,6 +178,12 @@
     // Save last channel estimation metrics.
     ch_est_sinr_db.store(metrics.sinr_dB, std::memory_order_relaxed);
     ch_est_evm.store(metrics.evm, std::memory_order_relaxed);
+    ch_est_cfo_Hz.store(metrics.cfo_Hz.value_or(std::numeric_limits<float>::quiet_NaN()),
+                        std::memory_order_relaxed);
+    ch_est_epre_dB.store(metrics.epre_dB.value_or(std::numeric_limits<float>::quiet_NaN()),
+                         std::memory_order_relaxed);
+    ch_est_t_align_tc.store(metrics.t_align.has_value() ? metrics.t_align->to_Tc() : invalid_t_align_tc,
+                            std::memory_order_relaxed);
   }
 
   std::atomic<uint64_t> sum_tbs                    = {};
@@ -178,6 +201,9 @@
   std::atomic<uint64_t> packed_max_data_latency_ns = default_packed_max_latency_ns;
   std::atomic<uint64_t> min_uci_latency_ns         = UINT64_MAX;
   std::atomic<uint64_t> max_uci_latency_ns         = 0;
+  std::atomic<float>    ch_est_cfo_Hz              = std::numeric_limits<float>::quiet_NaN();
+  std::atomic<float>    ch_est_epre_dB             = std::numeric_limits<float>::quiet_NaN();
+  std::atomic<int64_t>  ch_est_t_align_tc          = invalid_t_align_tc;
 };
 
 } // namespace ocudu
diff --git a/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp b/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
--- a/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
+++ b/lib/phy/upper/metrics/upper_phy_pusch_metrics_collector.cpp
@@ -114,6 +114,9 @@
   metrics.pusch_proc_metrics.cpu_usage_us         = pusch_processor_aggregator.get_cpu_usage_us();
   metrics.pusch_proc_metrics.sinr_dB              = pusch_processor_aggregator.get_ch_est_sinr();
   metrics.pusch_proc_metrics.evm                  = pusch_processor_aggregator.get_ch_est_evm();
+  metrics.pusch_proc_metrics.cfo_Hz               = pusch_processor_aggregator.get_ch_est_cfo_Hz();
+  metrics.pusch_proc_metrics.epre_dB              = pusch_processor_aggregator.get_ch_est_epre_dB();
+  metrics.pusch_proc_metrics.t_align              = pusch_processor_aggregator.get_ch_est_time_alignment();
   metrics.pusch_proc_metrics.decoding_bler        = pusch_processor_aggregator.get_decoding_bler();
   pusch_processor_aggregator.reset();
 }
diff --git a/lib/phy/upper/upper_phy_factories.cpp b/lib/phy/upper/upper_phy_factories.cpp
--- a/lib/phy/upper/upper_phy_factories.cpp
+++ b/lib/phy/upper/upper_phy_factories.cpp
@@ -858,9 +858,8 @@
       create_uci_decoder_factory_generic(short_block_det_factory, polar_dec_factory, crc_calc_factory);
   report_fatal_error_if_not(uci_dec_factory, "Invalid UCI decoder factory.");
 
-  // Enable EVM calculation if PUSCH SINR is obtained from EVM or if it is logged by the PHY.
-  bool enable_evm = (config.pusch_sinr_calc_method == channel_state_information::sinr_type::evm) ||
-                    (config.log_level == ocudulog::basic_levels::debug);
+  // EVM is exported to the scheduler and E2SM-KPM path, so it must be calculated at every log level.
+  bool enable_evm = true;
 
   // Enable post-equalization SINR if selected as PUSCH SINR method or if it is logged by the PHY.
   bool enable_eq_sinr = (config.pusch_sinr_calc_method == channel_state_information::sinr_type::post_equalization) ||
diff --git a/lib/scheduler/logging/cell_metrics_handler.cpp b/lib/scheduler/logging/cell_metrics_handler.cpp
--- a/lib/scheduler/logging/cell_metrics_handler.cpp
+++ b/lib/scheduler/logging/cell_metrics_handler.cpp
@@ -191,6 +191,18 @@
     if (crc_pdu.ul_rsrp_dBFS.has_value()) {
       ++u.data.nof_pusch_rsrp_reports;
       u.data.sum_pusch_rsrp += crc_pdu.ul_rsrp_dBFS.value();
+    }
+    if (crc_pdu.cfo_Hz.has_value()) {
+      u.data.cfo_Hz = crc_pdu.cfo_Hz;
+    }
+    if (crc_pdu.epre_dB.has_value()) {
+      u.data.epre_dB = crc_pdu.epre_dB;
+    }
+    if (crc_pdu.evm.has_value()) {
+      u.data.evm = crc_pdu.evm;
+    }
+    if (crc_pdu.time_advance_offset.has_value()) {
+      u.data.t_align = crc_pdu.time_advance_offset;
     }
     if (crc_pdu.tb_crc_success) {
       u.data.sum_ul_tb_bytes += tbs.value();
@@ -691,6 +703,10 @@
   ret.pusch_snr_db        = data.nof_pusch_snr_reports > 0 ? data.sum_pusch_snrs / data.nof_pusch_snr_reports : 0;
   ret.pusch_rsrp_db       = data.nof_pusch_rsrp_reports > 0 ? data.sum_pusch_rsrp / data.nof_pusch_rsrp_reports
                                                             : -std::numeric_limits<float>::infinity();
+  ret.cfo_Hz              = data.cfo_Hz;
+  ret.epre_dB             = data.epre_dB;
+  ret.evm                 = data.evm;
+  ret.t_align             = data.t_align;
   ret.ul_ri_stats         = data.ul_ri;
   ret.pucch_snr_db        = data.nof_pucch_snr_reports > 0 ? data.sum_pucch_snrs / data.nof_pucch_snr_reports : 0;
   ret.last_dl_olla        = last_dl_olla;
diff --git a/lib/scheduler/logging/cell_metrics_handler.h b/lib/scheduler/logging/cell_metrics_handler.h
--- a/lib/scheduler/logging/cell_metrics_handler.h
+++ b/lib/scheduler/logging/cell_metrics_handler.h
@@ -90,6 +90,11 @@
       sample_statistics<unsigned> dl_ri;
       /// UL RI statistics over the metrics report interval.
       sample_statistics<unsigned> ul_ri;
+      /// Last PUSCH PHY measurements observed in the report interval.
+      std::optional<float>         cfo_Hz;
+      std::optional<float>         epre_dB;
+      std::optional<float>         evm;
+      std::optional<phy_time_unit> t_align;
     };
 
     // This user provided constructor is added here to fix a Clang compilation error related to the use of nested types
OCUDU_2610_PATCH

# Source compatibility selects the patch; the numeric version is only a lower bound.
# Both profiles use full context (zero fuzz). Newer sources must pass every hunk.
rewrite_paths() {
  awk -v scheduler_cpp="$SCHED_METRICS_CPP" -v scheduler_h="$SCHED_METRICS_H" '
    /^diff --git / || /^--- / || /^\+\+\+ / {
      gsub("lib/scheduler/logging/(scheduler_metrics_handler|cell_metrics_handler)[.]cpp", scheduler_cpp)
      gsub("lib/scheduler/logging/(scheduler_metrics_handler|cell_metrics_handler)[.]h", scheduler_h)
    }
    { print }
  ' "$1" >"$PATCH_FILE"
}

forward_patch_applies() {
  patch --dry-run --batch --forward --fuzz="$PATCH_FUZZ" -p1 -d "$TARGET" \
    <"$PATCH_FILE" >"$TEMP_DIR/forward-$PROFILE.log" 2>&1
}
reverse_patch_applies() {
  patch --dry-run --batch --reverse --fuzz="$PATCH_FUZZ" -p1 -d "$TARGET" \
    <"$PATCH_FILE" >"$TEMP_DIR/reverse-$PROFILE.log" 2>&1
}

SELECTED=false
for PROFILE in 26-10 26-04; do
  if [[ $PROFILE == 26-10 ]]; then
    rewrite_paths "$CURRENT_PATCH"
  else
    rewrite_paths "$LEGACY_PATCH"
  fi
  if forward_patch_applies; then
    SELECTED=true
    break
  elif reverse_patch_applies; then
    printf 'The PHY-to-RIC metrics patch is already installed (profile %s) in OCUDU %s:\n  %s\n' \
      "$PROFILE" "$DETECTED_VERSION" "$TARGET"
    exit 0
  fi
done
if [[ $SELECTED != true ]]; then
  printf 'Neither source profile matches OCUDU %s. Forward-check diagnostics follow:\n' "$DETECTED_VERSION" >&2
  for PROFILE in 26-10 26-04; do
    printf '\nProfile %s:\n' "$PROFILE" >&2
    cat "$TEMP_DIR/forward-$PROFILE.log" >&2
  done
  die "Incompatible source regions or partial/local edits. No files were changed."
fi
printf 'Selected source profile: %s (full context, zero fuzz).\n' "$PROFILE"

if [[ "$MODE" == "check" ]]; then
  printf 'Validation successful. OCUDU %s is version-eligible and source-compatible:\n  %s\n' \
    "$DETECTED_VERSION" "$TARGET"
  exit 0
fi

TARGET_PARENT=${TARGET%/*}
TARGET_NAME=${TARGET##*/}
TIMESTAMP=$(date -u +%Y%m%dT%H%M%SZ)
BACKUP_PATH="$TARGET_PARENT/${TARGET_NAME}_before_phy_metrics_${TIMESTAMP}.tar.gz"
[[ ! -e "$BACKUP_PATH" ]] || die "Backup path already exists: $BACKUP_PATH"

tar -C "$TARGET" -czf "$BACKUP_PATH" -T "$AFFECTED_FILES"
printf 'Backup created:\n  %s\n' "$BACKUP_PATH"

rollback() {
  printf 'Patch verification failed; restoring the original files from the backup.\n' >&2
  tar -C "$TARGET" -xzf "$BACKUP_PATH"
}

if ! patch --no-backup-if-mismatch --batch --forward --fuzz="$PATCH_FUZZ" --reject-file=- -p1 -d "$TARGET" <"$PATCH_FILE"; then
  rollback
  die "Patch application failed. The original files were restored."
fi

if ! reverse_patch_applies; then
  rollback
  die "Post-application compatibility verification failed. The original files were restored."
fi

printf 'PHY-to-RIC metrics patch applied and verified successfully to OCUDU %s:\n  %s\n' \
  "$DETECTED_VERSION" "$TARGET"
printf 'Re-running this script is safe; it will report that the patch is already installed.\n'
