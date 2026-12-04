from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))

try:
    from .search_config import BACKUP_EXTRA_SITES, CANDIDATES_ARCHIVE, CANDIDATES_OVERRIDE, CANDIDATES_STOCK, CLIP_CONCURRENCY, CLIP_MODEL_NAME, CLIP_PRETRAINED, DEFAULT_BACKUP_LINKS_OUTPUT, DEFAULT_BACKUP_MISSING_OUTPUT, DEFAULT_INTRO_SECONDS, DEFAULT_LINKS_OUTPUT, DEFAULT_MISSING_OUTPUT, DEFAULT_SEARCH_INPUT, DEFAULT_SRT_PATH, DURATION_FILTER_SITES, DURATION_TOLERANCE_SECONDS, FLAT_SPREAD, GLOBAL_SEGMENT_CONCURRENCY, INITIAL_BACKOFF_SECONDS, INTRO_SECONDS, LOC_MIN_INTERVAL_SECONDS, LOC_PREVIEW_MIN_INTERVAL_SECONDS, MAX_BACKOFF_SECONDS, MAX_RETRIES, MEDIA_MODE_DEFAULT, MEDIA_MODE_NAMES, MIN_DURATIONS_FILENAME, PIXABAY_STRICT_TYPES, REL_MARGIN, REL_TOP_N, REL_TOP_N_EXPLICIT, REL_TOP_N_FRACTION, SCENE_ENCODE_BATCH, SEMAPHORE_DEFAULTS, SIM_ACCEPT_THRESHOLD, SIM_MIN_THRESHOLD, SOURCES_ARCHIVE, SOURCES_MIX, SOURCES_MODE_DEFAULT, SOURCES_MODE_NAMES, SOURCES_STOCK, STRONG_OWN_SIM, WIKIMEDIA_BLOCKLIST_WORDS, WIKIMEDIA_STRICT_BLOCK, WIKIMEDIA_STRICT_BLOCK_WORDS, _CAND_PER_SITE_ENV, _DEFAULT_WM_BLOCKLIST, _REL_TOP_N_ENV, _SOURCES_MODE_RAW, _WM_BLOCKLIST_ENV, build_min_durations, duration_verdict, intro_seconds_from_env, min_durations_path, parse_duration_seconds, parse_media_mode, parse_sources_mode, write_json_atomic, write_min_durations
except ImportError:
    from search_config import BACKUP_EXTRA_SITES, CANDIDATES_ARCHIVE, CANDIDATES_OVERRIDE, CANDIDATES_STOCK, CLIP_CONCURRENCY, CLIP_MODEL_NAME, CLIP_PRETRAINED, DEFAULT_BACKUP_LINKS_OUTPUT, DEFAULT_BACKUP_MISSING_OUTPUT, DEFAULT_INTRO_SECONDS, DEFAULT_LINKS_OUTPUT, DEFAULT_MISSING_OUTPUT, DEFAULT_SEARCH_INPUT, DEFAULT_SRT_PATH, DURATION_FILTER_SITES, DURATION_TOLERANCE_SECONDS, FLAT_SPREAD, GLOBAL_SEGMENT_CONCURRENCY, INITIAL_BACKOFF_SECONDS, INTRO_SECONDS, LOC_MIN_INTERVAL_SECONDS, LOC_PREVIEW_MIN_INTERVAL_SECONDS, MAX_BACKOFF_SECONDS, MAX_RETRIES, MEDIA_MODE_DEFAULT, MEDIA_MODE_NAMES, MIN_DURATIONS_FILENAME, PIXABAY_STRICT_TYPES, REL_MARGIN, REL_TOP_N, REL_TOP_N_EXPLICIT, REL_TOP_N_FRACTION, SCENE_ENCODE_BATCH, SEMAPHORE_DEFAULTS, SIM_ACCEPT_THRESHOLD, SIM_MIN_THRESHOLD, SOURCES_ARCHIVE, SOURCES_MIX, SOURCES_MODE_DEFAULT, SOURCES_MODE_NAMES, SOURCES_STOCK, STRONG_OWN_SIM, WIKIMEDIA_BLOCKLIST_WORDS, WIKIMEDIA_STRICT_BLOCK, WIKIMEDIA_STRICT_BLOCK_WORDS, _CAND_PER_SITE_ENV, _DEFAULT_WM_BLOCKLIST, _REL_TOP_N_ENV, _SOURCES_MODE_RAW, _WM_BLOCKLIST_ENV, build_min_durations, duration_verdict, intro_seconds_from_env, min_durations_path, parse_duration_seconds, parse_media_mode, parse_sources_mode, write_json_atomic, write_min_durations

try:
    from .search_filters import FatalConfigError, PREVIEW_HEADERS, PREVIEW_REFERERS, SEARCH_LOC_MAX_RETRIES, SEARCH_LOC_TIMEOUT_SECONDS, SESSION_USER_AGENT, WIKIMEDIA_PREVIEW_CONCURRENCY, WIKIMEDIA_PREVIEW_MIN_INTERVAL_SECONDS, _FUZZY_WORD_RATIO_THRESHOLD, _MIN_FUZZY_WORD_LEN, _WM_FREE_PREFIXES, _WM_PD_RE, _WORD_RE, _fuzzy_word_match, _normalize_for_match, _wm_blocked_impl, _wm_forms, _wm_phrase_in, _wm_word_in, loc_license_ok, nasa_license_ok, strip_html, text_matches_keywords, wikimedia_block_reason, wikimedia_blocked, wikimedia_license_ok
except ImportError:
    from search_filters import FatalConfigError, PREVIEW_HEADERS, PREVIEW_REFERERS, SEARCH_LOC_MAX_RETRIES, SEARCH_LOC_TIMEOUT_SECONDS, SESSION_USER_AGENT, WIKIMEDIA_PREVIEW_CONCURRENCY, WIKIMEDIA_PREVIEW_MIN_INTERVAL_SECONDS, _FUZZY_WORD_RATIO_THRESHOLD, _MIN_FUZZY_WORD_LEN, _WM_FREE_PREFIXES, _WM_PD_RE, _WORD_RE, _fuzzy_word_match, _normalize_for_match, _wm_blocked_impl, _wm_forms, _wm_phrase_in, _wm_word_in, loc_license_ok, nasa_license_ok, strip_html, text_matches_keywords, wikimedia_block_reason, wikimedia_blocked, wikimedia_license_ok

try:
    from .search_rate import CLIP_ENCODE_STATS, CLIP_TIMING_DEBUG_LOGGER, PEXELS_WINDOW_SECONDS, PIXABAY_429_FALLBACK_PAUSE_SECONDS, PIXABAY_429_MAX_RETRIES, PIXABAY_429_RESET_MARGIN_SECONDS, PIXABAY_429_RESET_SANE_MAX_SECONDS, PIXABAY_CLOSE_AFTER_RETRIES_SECONDS, PIXABAY_RPM_DEFAULT, PIXABAY_RPM_MAX, PIXABAY_WINDOW_SECONDS, PREVIEW_FETCH_STATS, RATE_LIMITER_DEBUG_LOGGER, RATE_LIMITER_WAIT_STATS, RateConfig, RateLimiter, SiteClosures, SiteStats, SiteTemporarilyClosed, SlidingWindowBudget, TimingStats, _env_number, _fmt_secs, format_timing_summary_lines, load_rate_config, log_site_stats_summary, log_timing_stats_summary, pixabay_reset_pause, retry_wait_plan
except ImportError:
    from search_rate import CLIP_ENCODE_STATS, CLIP_TIMING_DEBUG_LOGGER, PEXELS_WINDOW_SECONDS, PIXABAY_429_FALLBACK_PAUSE_SECONDS, PIXABAY_429_MAX_RETRIES, PIXABAY_429_RESET_MARGIN_SECONDS, PIXABAY_429_RESET_SANE_MAX_SECONDS, PIXABAY_CLOSE_AFTER_RETRIES_SECONDS, PIXABAY_RPM_DEFAULT, PIXABAY_RPM_MAX, PIXABAY_WINDOW_SECONDS, PREVIEW_FETCH_STATS, RATE_LIMITER_DEBUG_LOGGER, RATE_LIMITER_WAIT_STATS, RateConfig, RateLimiter, SiteClosures, SiteStats, SiteTemporarilyClosed, SlidingWindowBudget, TimingStats, _env_number, _fmt_secs, format_timing_summary_lines, load_rate_config, log_site_stats_summary, log_timing_stats_summary, pixabay_reset_pause, retry_wait_plan

try:
    from .search_models import CAND_KINDS, Candidate, Context, SegmentSpec, cand_key, kind_of_media_type
except ImportError:
    from search_models import CAND_KINDS, Candidate, Context, SegmentSpec, cand_key, kind_of_media_type

try:
    from .search_scoring import ClipScorer, EmbeddingCache, RankResult, _ClipEncodeError, compute_sims, effective_top_n, rank_candidate, rank_decision
except ImportError:
    from search_scoring import ClipScorer, EmbeddingCache, RankResult, _ClipEncodeError, compute_sims, effective_top_n, rank_candidate, rank_decision

try:
    from .search_http import _take_request_slot, cached_search, http_get_json
except ImportError:
    from search_http import _take_request_slot, cached_search, http_get_json

try:
    from .search_sites import COMMONS_VIDEO_EXTENSIONS, DIRECT_ALLOWED_HOSTS, DIRECT_HOSTS_BY_SITE, SITE_SEARCH_FUNCS, _clean_url, _commons_video_skip_logged, _nasa_manifest_resolver, direct_fallback_reason, parse_direct_links, pexels_photo_direct, pexels_video_direct, pick_final_url, pixabay_photo_direct, pixabay_video_direct, search_loc, search_nasa, search_pexels, search_pixabay, search_wikimedia, site_skipped_in_video_only, summarize_direct_links, video_only_skip_message
except ImportError:
    from search_sites import COMMONS_VIDEO_EXTENSIONS, DIRECT_ALLOWED_HOSTS, DIRECT_HOSTS_BY_SITE, SITE_SEARCH_FUNCS, _clean_url, _commons_video_skip_logged, _nasa_manifest_resolver, direct_fallback_reason, parse_direct_links, pexels_photo_direct, pexels_video_direct, pick_final_url, pixabay_photo_direct, pixabay_video_direct, search_loc, search_nasa, search_pexels, search_pixabay, search_wikimedia, site_skipped_in_video_only, summarize_direct_links, video_only_skip_message

try:
    from .search_pipeline import ARCHIVE_SITES, LOG_META_MAX_LEN, PREVIEW_DEBUG_LOGGER, SOURCES_WARN_LIMIT, STOCK_SITES, Variant, _backup_pool, _best_effort, _cascade_normal, _choice_key, _claim_first, _entity_name_query, _fetch_preview_bytes_impl, _how, _is_latin_text, _mark_final, _mark_pass, _norm_query, _pixabay_first, _process_mixed, _process_single, _record_choice, _stats_key, _strip_names, allowed_sites, alt_cascade, archive_allowed, backup_candidate_sites, best_effort_order, build_cascade, candidate_log_meta, candidates_cap, effective_segment, entity_filter_applies, fallback_sites, fetch_and_filter, fetch_preview_bytes, filter_sites_by_mode, final_segments, finalize_candidate, find_backup, intro_search_view, is_intro, is_strong, mode3_view, other_media_type, pexels_slug, process_segment, process_segment_inner, run_backup_pass, run_variant, score_candidates, select_accepted, should_switch_type, summarize_choices, summarize_type_switch, try_claim_backup, try_claim_pool, validate_switch_inputs
except ImportError:
    from search_pipeline import ARCHIVE_SITES, LOG_META_MAX_LEN, PREVIEW_DEBUG_LOGGER, SOURCES_WARN_LIMIT, STOCK_SITES, Variant, _backup_pool, _best_effort, _cascade_normal, _choice_key, _claim_first, _entity_name_query, _fetch_preview_bytes_impl, _how, _is_latin_text, _mark_final, _mark_pass, _norm_query, _pixabay_first, _process_mixed, _process_single, _record_choice, _stats_key, _strip_names, allowed_sites, alt_cascade, archive_allowed, backup_candidate_sites, best_effort_order, build_cascade, candidate_log_meta, candidates_cap, effective_segment, entity_filter_applies, fallback_sites, fetch_and_filter, fetch_preview_bytes, filter_sites_by_mode, final_segments, finalize_candidate, find_backup, intro_search_view, is_intro, is_strong, mode3_view, other_media_type, pexels_slug, process_segment, process_segment_inner, run_backup_pass, run_variant, score_candidates, select_accepted, should_switch_type, summarize_choices, summarize_type_switch, try_claim_backup, try_claim_pool, validate_switch_inputs

try:
    from .search_cli import _CaptureWarnings, _SRT_TIME_RE, amain, format_rate_summary_line, load_requests, load_srt_starts, main, run_retry_pass, run_search, split_skipped
except ImportError:
    from search_cli import _CaptureWarnings, _SRT_TIME_RE, amain, format_rate_summary_line, load_requests, load_srt_starts, main, run_retry_pass, run_search, split_skipped

try:
    from .search_selftest import _selftest
except ImportError:
    from search_selftest import _selftest

if __name__ == '__main__':
    main()
