from pathlib import Path
import json
import yaml

from Generate.core import config_loader
from Generate.core import gemini_prompts
from Generate.core.prompt_check import RulesValues


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pov_cartoon_profiles_load():
    for profile_name in ("pov_cartoon", "pov_cartoon_i2v"):
        assert config_loader.profile_exists(profile_name), f"Missing profile: {profile_name}"
        pdir = config_loader.profile_dir(profile_name)
        assert (pdir / "profile.yaml").is_file()
        assert (pdir / "prompts" / "style.md").is_file()
        if profile_name == "pov_cartoon":
            assert (pdir / "prompts" / "preset.md").is_file()
        assert (pdir / "workflow.json").is_file()
        assert (pdir / "bindings.json").is_file()
        assert (pdir / "weights.json").is_file()

        json.loads((pdir / "workflow.json").read_text(encoding="utf-8"))
        json.loads((pdir / "bindings.json").read_text(encoding="utf-8"))
        json.loads((pdir / "weights.json").read_text(encoding="utf-8"))

        rules_path = pdir / "prompts" / "rules.yaml"
        if rules_path.is_file() and profile_name == "pov_cartoon":
            rules = gemini_prompts.load_rules(rules_path)
            assert rules.hero_canon == "white_skin"


def test_white_skin_hero_canon_allows_clothing_and_requires_white_skin():
    ok_prompt = (
        "The main character with pure flat white skin wearing a grey sweater and dark trousers "
        "stands beside an adult woman with warm natural skin tones in a bright kitchen."
    )
    reasons_ok = gemini_prompts._batch_style_reasons(ok_prompt, hero_canon="white_skin")
    assert gemini_prompts._HERO_CANON_REASON not in reasons_ok
    assert gemini_prompts._TYPE_B_ON_HERO_REASON not in reasons_ok

    missing_skin_prompt = (
        "The main character wearing a grey sweater stands beside an adult woman "
        "with warm natural skin tones in a bright kitchen."
    )
    reasons_missing = gemini_prompts._batch_style_reasons(missing_skin_prompt, hero_canon="white_skin")
    assert gemini_prompts._HERO_CANON_REASON in reasons_missing
    assert gemini_prompts._TYPE_B_ON_HERO_REASON not in reasons_missing


def test_stick_hero_canon_preserves_cartoon_behavior():
    prompt = "The main character wearing a grey sweater stands in a bright kitchen."
    reasons = gemini_prompts._batch_style_reasons(prompt, hero_canon="stick")
    assert gemini_prompts._HERO_CANON_REASON in reasons
    assert gemini_prompts._TYPE_B_ON_HERO_REASON in reasons

    rules_white = RulesValues(hero_canon="white_skin")
    content_white = gemini_prompts._content_rules("image", max_characters=4, rules=rules_white)
    assert gemini_prompts._TYPE_AB_CLOTHING_LINE not in content_white

    rules_stick = RulesValues(hero_canon="stick")
    content_stick = gemini_prompts._content_rules("image", max_characters=4, rules=rules_stick)
    assert gemini_prompts._TYPE_AB_CLOTHING_LINE in content_stick


def test_white_skin_hero_canon_hint_and_rework_text():
    problem = gemini_prompts._PARSE_PREFIX + gemini_prompts._HERO_CANON_REASON
    white_hint = gemini_prompts._parse_hint_en(problem, hero_canon="white_skin")
    assert "white skin" in white_hint.lower()
    assert "stick body" not in white_hint.lower()

    stick_hint = gemini_prompts._parse_hint_en(problem, hero_canon="stick")
    assert "stick body" in stick_hint.lower()

    rework_white = gemini_prompts._rework_text([problem], hero_canon="white_skin")
    assert "white skin" in rework_white.lower()
    assert "stick body" not in rework_white.lower()


def test_pov_cartoon_workflow_yaml_valid():
    wf_path = REPO_ROOT / ".github" / "workflows" / "pov-cartoon-generate.yml"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert data["name"] == "POV Cartoon Generate"
    env = data.get("jobs", {}).get("generate", {}).get("env", {})
    assert env.get("PHOTO_PROFILE") == "pov_cartoon"
    assert "pov_cartoon_i2v" in str(env.get("VIDEO_PROFILE", ""))


def test_pov_cartoon_joint_scene_no_mouth_conflict() -> None:
    from Generate.core.gemini_parse_validate import _batch_style_reasons
    from Generate.core.gemini_style_check import _MOUTH_REASON

    prompt = (
        "Medium 2D editorial comic scene in a warm cream bank office as the main character, "
        "a proportional adult man with pure flat white skin, neat short dark hair, small solid black dot eyes, "
        "thin curved eyebrows, a simple curved-line nose, a worried wavy mouth, and a burgundy sweater "
        "over a white collared shirt, sits across a walnut desk from Holger, a bank advisor with warm natural "
        "skin tones, neat brown hair, a charcoal suit and tie, and a closed-line smile."
    )
    reasons = _batch_style_reasons(prompt, hero_canon="white_skin")
    assert _MOUTH_REASON not in reasons
