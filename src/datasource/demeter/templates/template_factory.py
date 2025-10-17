import importlib
import inspect
import random
import time
from typing import Any, Tuple

from datasource.demeter.templates import col_type_template, ent_link_template, fetaqa_template, hitab_template, \
    hybridqa_template, infotabs_templates, rel_extraction_template, tabfact_template, tabmwp_template, tatqa_template, \
    totto_template, wikibio_template, wikitq_template


def generate_random_template(task: str, **kwargs: Any) -> Tuple[str, str]:
    """
    Fetch a single random prompt template for the specified task.

    Parameters
    ----------
    task : str
        The dotted-path module name that implements the task’s `prompt_variations`
        function (e.g., "totto", "fe_taqa", "turl.column_type").
    **kwargs
        Optional keyword arguments forwarded to the module’s `prompt_variations`
        (e.g., include_no_section=True, include_no_unit=False).

    Returns
    -------
    str
        One randomly-selected template string.  It is returned exactly as
        produced by the module; you can later format it with concrete values.

    Raises
    ------
    ImportError
        If the module cannot be imported.
    AttributeError
        If the module lacks a `prompt_variations` callable.
    """

    # Dynamically import the task module.
    #mod = importlib.import_module(task_name)
    match task:
        case "col_type":
            mod = col_type_template
        case "ent_link":
            mod = ent_link_template
        case "fetaqa":
            mod = fetaqa_template
        case "hitab":
            mod = hitab_template
        case "hybridqa":
            mod = hybridqa_template
        case "infotabs":
            mod = infotabs_templates
        case "rel_extraction":
            mod = rel_extraction_template
        case "tabfact":
            mod = tabfact_template
        case "tabmwp":
            mod = tabmwp_template
        case "tat-qa":
            mod = tatqa_template
        case "totto":
            mod = totto_template
        case "wikibio":
            mod = wikibio_template
        case "wikitq":
            mod = wikitq_template
        case _:
            raise ValueError(f"No templates for task {task}")

    try:
        prompt_variations = getattr(mod, "prompt_variations")
    except AttributeError as exc:
        raise AttributeError(f"Module '{task}' has no 'prompt_variations'") from exc

    # Pass only the kwargs that the target function actually accepts.
    sig = inspect.signature(prompt_variations)
    forwarded = {k: v for k, v in kwargs.items() if k in sig.parameters}

    # Request a single template; fall back to full list if `max_prompts` unsupported.
    #s_time = round(time.time() * 1000)
    templates, outputs = prompt_variations(max_prompts=1, shuffle=True, **forwarded)
    #e_time = round(time.time() * 1000)
    #print(f"Delta: {e_time-s_time}")

    if not templates:
        raise ValueError(f"No templates generated for task '{task}'")

    return templates[0], outputs[0]

if __name__ == '__main__':
    tasks = ["col_type", "ent_link", "rel_extraction", "fetaqa", "hitab", "tabfact", "tat-qa",
			"tabmwp", "infotabs", "totto", "hybridqa", "wikitq", "wikibio"]
    for task in tasks:
        print(task)
        generate_random_template(task=task)
        print(generate_random_template(task=task))
        print("------------------------------------------------------------\n\n")