{
"return_code": {{returncode}}
"stdout": {{stdout | tojson}}
{%- if stderr %}"stderr": {{stderr | tojson}}{% endif -%}
}
