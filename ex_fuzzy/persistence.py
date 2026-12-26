"""
Persistence Module for Ex-Fuzzy Library

This module provides functionality for loading and saving fuzzy rule systems and fuzzy variables
from/to plain text format. It enables serialization and deserialization of fuzzy systems
for persistence and portability.

Main Components:
    - Fuzzy rule loading and saving
    - Fuzzy variable loading and saving
    - Text-based serialization format support
    - Support for Type-1 and Type-2 fuzzy systems

The text format follows a specific structure that allows complete reconstruction
of fuzzy systems including membership functions, linguistic variables, and rule bases.
"""
import numpy as np
import re

modifier_string_pattern = r'\(MOD\s+(\w+)\)'
_MOD_CLAUSE = re.compile(r'\(MOD\s+([^)]+)\)')
# Rule text keywords are matched as whole words, so variable and linguistic
# label names may contain them (DISTANCE, WITHIN, ...).
_WITH_SPLIT = re.compile(r'\sWITH\s')
_AND_SPLIT = re.compile(r'\sAND\s')
_IS_SPLIT = re.compile(r'\sIS\s')
# A condition over ordered terms reads ``IS at least <term>`` or ``IS at most <term>``.
_ORDINAL_PREFIX = (('at least ', 'at_least'), ('at most ', 'at_most'))
_ORDINAL_TEXT = re.compile(r'\sIS\s+at (?:least|most) ')
# Line after the header of a variable that offers ordinal conditions (written only for those).
_ORDINAL_LINE = 'Ordinal conditions'
# ``Compound;<name>;<term index>,<term index>...`` after the header: a named compound term (only if there are any).
_COMPOUND_PREFIX = 'Compound;'
#: Sets written on one line without a domain, as ``name;;<kind>;<parameters>`` (see :func:`print_fuzzy_variable`).
_EXACT_KINDS = ('interval', 'ramp', 'support', 'product', 'union')
_IF_PREFIX = re.compile(r'^IF\s+')
_THEN_SPLIT = re.compile(r'\sTHEN\s')
_STATISTIC = {key: re.compile(rf'(?:^|[\s,]){key}\s+([^\s,]+)') for key in ('DS', 'ACC', 'WGHT')}


def _statistic(text: str, key: str):
    """The value of a ``KEY value`` statistic in a WITH clause, or None when absent."""
    match = _STATISTIC[key].search(text)
    return float(match.group(1)) if match else None

from . import fuzzy_sets as fs
from . import rules


def _condition_code(variables: list, index: int, value_names: list, text: str, compound_names: dict = None) -> int:
    """
    Code of the condition ``text`` (``<term>``, ``at least <term>``, ``at most <term>`` or the name of a compound
    term of the variable) of variable ``index``.

    A variable without ordinal conditions is replaced in ``variables`` by a copy that has them when an
    ``at least`` / ``at most`` condition is read, so the rules of a printed model load without its variable
    file saying so.

    ``compound_names`` is the load's own cache of the names of the compound terms of each variable (by index), so a
    variable's list is read once; the entry of a variable that is replaced is dropped.
    """
    if text in value_names:
        return value_names.index(text)
    if compound_names is None:
        names = [name for name, _ in variables[index].compound]
    elif index in compound_names:
        names = compound_names[index]
    else:
        names = [name for name, _ in variables[index].compound]
        try:
            names = frozenset(names)
        except TypeError:  # names that cannot be hashed are searched in the list
            pass
        compound_names[index] = names
    if text in names:
        return variables[index].condition_code('any_of', text)
    for prefix, operator in _ORDINAL_PREFIX:
        if text.startswith(prefix) and text[len(prefix):].strip() in value_names:
            variable = variables[index]
            if not variable.ordinal:
                variable = fs.enable_ordinal_conditions([variable])[0]
                variables[index] = variable
                if compound_names is not None:
                    compound_names.pop(index, None)
            return variable.condition_code(operator, value_names.index(text[len(prefix):].strip()))
    return value_names.index(text)  # unknown value: the ValueError of a missing term


def _recode_compound(old_variable, new_variable, index: int, rule_lists: list, current) -> None:
    """
    Gives the compound conditions already read for a variable the codes they have in the variable that replaced it.

    A variable without ordinal conditions numbers its conditions as its terms, then its compound terms; with them,
    as its terms, the ``at least`` and ``at most`` conditions, then its compound terms. The codes read before the
    variable was replaced (``rule_lists``: the rules read so far, those of the rule bases already built too;
    ``current``: the conditions of the rule being read, a list or a ``{feature: code}`` dict) would otherwise keep
    the old numbering and could equal an ``at least`` code. The terms keep their codes.
    """
    old_size = old_variable.n_conditions() - len(old_variable.compound)  # the first compound code
    new_size = new_variable.n_conditions() - len(new_variable.compound)
    if old_size == new_size:
        return
    for rules_read in rule_lists:
        for rule in rules_read:
            if rule[index] >= old_size:
                rule[index] = rule[index] - old_size + new_size
    if isinstance(current, dict):
        if current.get(index, -1) >= old_size:
            current[index] = current[index] - old_size + new_size
    elif current[index] >= old_size:
        current[index] = current[index] - old_size + new_size


def _compound_lines(fuzzy_variable) -> str:
    """The ``Compound;name;indexes`` lines of a variable's named compound terms (empty without any)."""
    return ''.join(f'{_COMPOUND_PREFIX}{name};' + ','.join(str(ix) for ix in indexes) + '\n'
                   for name, indexes in getattr(fuzzy_variable, 'compound', ()))


def _extract_mod_word(text):
    """
    Extract modifier word from a string containing MOD pattern.

    Args:
        text (str): Input text containing modifier pattern like "(MOD word)"

    Returns:
        str or None: The extracted modifier word, or None if no pattern found

    Example:
        >>> _extract_mod_word("variable IS value (MOD very)")
        'very'
    """
    match = _MOD_CLAUSE.search(text)
    if match:
        return match.group(1)
    return None


def _remove_mod_completely(text):
    """
    Remove modifier pattern completely from text.

    Args:
        text (str): Input text containing modifier pattern like "(MOD word)"

    Returns:
        str: Text with modifier pattern removed

    Example:
        >>> _remove_mod_completely("variable IS value (MOD very)")
        'variable IS value '
    """
    return _MOD_CLAUSE.sub('', text)


def remove_parentheses(text):
    """
    Remove all content within parentheses from text.

    Args:
        text (str): Input text that may contain parentheses

    Returns:
        str: Text with all parenthetical content removed

    Example:
        >>> remove_parentheses("DS 0.85 (ACC 0.92), (WGHT 1.0)")
        'DS 0.85 , '
    """
    return re.sub(r'\(.*?\)', '', text)


def _build_rule_base(fuzzy_type: fs.FUZZY_SETS, fuzzy_variables: list, rule_list: list) -> rules.RuleBase:
    """
    Build the rule base class that corresponds to the fuzzy set type.

    Args:
        fuzzy_type (fs.FUZZY_SETS): Type of the fuzzy sets in the antecedents.
        fuzzy_variables (list): Antecedent fuzzy variables.
        rule_list (list): Rules of the rule base.

    Returns:
        rules.RuleBase: A Type-1, Type-2 or general Type-2 rule base.
    """
    if fuzzy_type == fs.FUZZY_SETS.t1:
        return rules.RuleBaseT1(fuzzy_variables, rule_list)
    elif fuzzy_type == fs.FUZZY_SETS.t2:
        return rules.RuleBaseT2(fuzzy_variables, rule_list)
    return rules.RuleBaseGT2(fuzzy_variables, rule_list)


def load_fuzzy_rules(rules_printed: str, fuzzy_variables: list, rule_format: str = 'auto') -> rules.MasterRuleBase:
    """
    Load fuzzy rules from a text string representation.

    This function parses a text-based representation of fuzzy rules and constructs
    a MasterRuleBase object containing all the rules organized by consequent classes.

    Args:
        rules_printed (str): Text representation of fuzzy rules following the
            ex-fuzzy format. Each rule starts with "IF" and lists antecedents
            connected by "AND", optionally followed by "WITH" and any of the
            statistics dominance score (DS), accuracy (ACC) and weight (WGHT).
            A "THEN" clause is ignored: the consequent is the rule base the
            rule is listed under.
        fuzzy_variables (list): List of fuzzyVariable objects that define the
            linguistic variables and their membership functions used in the rules.
        rule_format (str): how the rules store their antecedents: 'dense', 'sparse'
            (only the listed conditions, ``rules.SparseRule``) or 'auto' (sparse when the
            dense rules would exceed ``rules.DENSE_RULES_MAX_BYTES``); see
            ``rules.resolve_rule_format``. A sparse rule keeps modifiers only if the text
            has a (MOD ...) clause; a dense one always has them (1 where none is given),
            which is the same inference.

    Returns:
        rules.MasterRuleBase: A MasterRuleBase object containing all parsed rules
            organized by consequent classes, with proper rule bases for each class.

    Raises:
        ValueError: If the text format is invalid or contains unrecognized elements
        IndexError: If referenced linguistic variables or values are not found

    Example:
        >>> rules_text = '''Rules for class_1:
        ... IF var1 IS low AND var2 IS high WITH DS 0.85 (ACC 0.92)
        ... Rules for class_2:
        ... IF var1 IS high WITH DS 0.78 (ACC 0.88)'''
        >>> master_rb = load_fuzzy_rules(rules_text, fuzzy_variables)

    Note:
        The text format supports:
        - Multiple rule bases for different consequent classes
        - Ordinal conditions ``IS at least term`` / ``IS at most term``; a variable without them is replaced
          in the returned rule base by a copy that has them
        - Named compound terms ``IS <name>``, which the given variables must already have (see
          ``load_fuzzy_variables``)
        - Rule modifiers using (MOD modifier_name) syntax
        - Accuracy and weight information in parentheses
        - Don't care conditions (variables not mentioned in antecedents)
    """
    consequent = 0
    if _ORDINAL_TEXT.search(rules_printed):
        fuzzy_variables = list(fuzzy_variables)  # a condition may swap a variable for a copy that has them
    linguistic_variables_names = [linguistic_variable.name for linguistic_variable in fuzzy_variables]
    variable_index = {}
    for ix, name in enumerate(linguistic_variables_names):
        variable_index.setdefault(name, ix)  # the first of equal names, as list.index finds it
    value_names = {fuzzy_variables[ix].name : [x.name for x in fuzzy_variables[ix]] for ix in range(len(fuzzy_variables))}
    lines = rules_printed.splitlines()
    sparse = rules.resolve_rule_format(rule_format, sum(line.startswith('IF') for line in lines),
                                       len(fuzzy_variables)) == 'sparse'
    # Named modifiers are printed by name, any other exponent by its value.
    modifier_values = {name: value for value, name in rules.modifiers_names.items()}
    fz_type = fuzzy_variables[0].fuzzy_type()
    consequent_names = []
    ds_mode = 0
    reconstructed_rules = []
    mrule_base = None
    compound_names = {}
    for line in lines:
        if line.startswith('IF'):
            # Is a rule. The WITH clause and each of its statistics are optional, and a
            # THEN clause is ignored: the consequent is the rule base the rule belongs to.
            parts = _WITH_SPLIT.split(line, maxsplit=1)
            antecedents = _THEN_SPLIT.split(parts[0], maxsplit=1)[0]
            statistics = remove_parentheses(parts[1]) if len(parts) > 1 else ''
            rule_score = _statistic(statistics, 'DS')
            rule_acc = _statistic(statistics, 'ACC')
            rule_weight = _statistic(statistics, 'WGHT')
            if sparse:
                modifiers = None  # a dense array only if the rule has a (MOD ...) clause
                init_rule_antecedents = {}
            else:
                modifiers = np.ones((len(fuzzy_variables),))
                init_rule_antecedents = [-1] * len(fuzzy_variables)  # -1 is dont care

            for antecedent in _AND_SPLIT.split(antecedents):
                antecedent = _IF_PREFIX.sub('', antecedent.strip())
                has_modifier = '(MOD' in antecedent  # the pattern needs this text: most conditions have no clause
                modifier_word = _extract_mod_word(antecedent) if has_modifier else None
                if has_modifier:
                    antecedent = _remove_mod_completely(antecedent)

                antecedent_name, antecedent_value = _IS_SPLIT.split(antecedent, maxsplit=1)
                antecedent_name = antecedent_name.strip()
                antecedent_value = antecedent_value.strip()
                if antecedent_name not in variable_index:
                    raise ValueError(f'{antecedent_name!r} is not in list')
                antecedent_index = variable_index[antecedent_name]
                variable_read = fuzzy_variables[antecedent_index]
                antecedent_value_index = _condition_code(
                    fuzzy_variables, antecedent_index, value_names[antecedent_name], antecedent_value, compound_names)
                if fuzzy_variables[antecedent_index] is not variable_read:
                    # The variable was replaced by a copy with ordinal conditions, which moves its compound codes.
                    built = [] if mrule_base is None else [rule_base.rules for rule_base in mrule_base.rule_bases]
                    _recode_compound(variable_read, fuzzy_variables[antecedent_index], antecedent_index,
                                     built + [reconstructed_rules], init_rule_antecedents)

                init_rule_antecedents[antecedent_index] = antecedent_value_index
                if modifier_word is not None:
                    modifier_word = modifier_word.strip()
                    if modifiers is None:
                        modifiers = np.ones((len(fuzzy_variables),))
                    if modifier_word in modifier_values:
                        modifiers[antecedent_index] = modifier_values[modifier_word]
                    else:
                        modifiers[antecedent_index] = float(modifier_word)

            if sparse:
                rule_simple = rules.SparseRule(init_rule_antecedents, 0, n_features=len(fuzzy_variables))
            else:
                rule_simple = rules.RuleSimple(init_rule_antecedents, 0)
            if rule_score is not None:
                rule_simple.score = rule_score
            if rule_acc is not None:
                rule_simple.accuracy = rule_acc
            if rule_weight is not None:
                rule_simple.weight = rule_weight
                ds_mode = 2

            rule_simple.modifiers = modifiers

            reconstructed_rules.append(rule_simple)

        elif line.startswith('Rules'):
            #New consequent
            consequent_name = line.split(':')[-1].strip()
            consequent_names.append(consequent_name)
            if consequent >= 1:
                rule_base = _build_rule_base(fz_type, fuzzy_variables, reconstructed_rules)
                if mrule_base is None:
                    mrule_base = rules.MasterRuleBase([rule_base])
                else:
                    mrule_base.add_rule_base(rule_base)

            reconstructed_rules = []
            consequent += 1

    # We add the last rule base. Text without 'Rules for' headers is one rule base.
    last_rule_base = _build_rule_base(fz_type, fuzzy_variables, reconstructed_rules)
    if mrule_base is None:
        mrule_base = rules.MasterRuleBase([last_rule_base])
    else:
        mrule_base.add_rule_base(last_rule_base)
    mrule_base.ds_mode = ds_mode
    if consequent_names:
        mrule_base.rename_cons(consequent_names)

    return mrule_base


def _numbers(values) -> str:
    return ','.join(repr(float(value)) for value in values)


def _factor_text(fuzzy_set) -> str:
    """One factor of a product set as ``kind:parameters[:domain]``; floats are written exactly."""
    if isinstance(fuzzy_set, fs.rampFS):
        return f'ramp:{_numbers([fuzzy_set.center, fuzzy_set.h])},{fuzzy_set.direction}'
    if isinstance(fuzzy_set, fs.supportFS):
        return 'support:' + _numbers([fuzzy_set.low, fuzzy_set.high, fuzzy_set.margin])
    if isinstance(fuzzy_set, fs.intervalFS):
        return 'interval:' + _numbers([fuzzy_set.low, fuzzy_set.high])
    if isinstance(fuzzy_set, fs.categoricalFS):
        if not isinstance(fuzzy_set.category, (int, float, np.number)):
            raise ValueError('A product set can be saved with numeric categories only, got '
                             f'{fuzzy_set.category!r}.')
        return 'cat:' + _numbers([fuzzy_set.category])
    kinds = {fs.gaussianFS: 'gauss', fs.triangularFS: 'tri', fs.FS: 'trap'}
    if type(fuzzy_set) not in kinds:
        raise ValueError(f'A {type(fuzzy_set).__name__} cannot be saved as a factor of a product set.')
    domain = '' if fuzzy_set.domain is None else _numbers(fuzzy_set.domain)
    return f'{kinds[type(fuzzy_set)]}:{_numbers(fuzzy_set.membership_parameters)}:{domain}'


def _factor_from_text(text: str):
    kind, rest = text.split(':', 1)
    if kind == 'ramp':
        center, h, direction = rest.split(',')
        return fs.rampFS('', float(center), float(h), direction)
    if kind in ('support', 'interval', 'cat'):
        values = [float(value) for value in rest.split(',')]
        if kind == 'support':
            return fs.supportFS('', *values)
        return fs.intervalFS('', *values) if kind == 'interval' else fs.categoricalFS('', values[0])
    classes = {'gauss': fs.gaussianFS, 'tri': fs.triangularFS, 'trap': fs.FS}
    if kind not in classes:
        raise ValueError(f'Unknown factor {kind!r} of a product set.')
    parameters, domain = rest.split(':')
    return classes[kind]('', [float(value) for value in parameters.split(',')],
                         [float(value) for value in domain.split(',')] if domain else None)


def _exact_set_line(fuzzy_set) -> str:
    """A set without a domain (interval, ramp, support, product or union) as ``name;;<kind>;<parameters>``."""
    if isinstance(fuzzy_set, fs.productFS):
        return f"{fuzzy_set.name};;product;{'|'.join(_factor_text(factor) for factor in fuzzy_set.factors)}\n"
    if isinstance(fuzzy_set, fs.unionFS):
        return f"{fuzzy_set.name};;union;{'|'.join(_factor_text(member) for member in fuzzy_set.members)}\n"
    kind, parameters = _factor_text(fuzzy_set).split(':', 1)
    return f'{fuzzy_set.name};;{kind};{parameters}\n'


def _exact_set_from_line(name: str, kind: str, parameters: str):
    if kind == 'product':
        return fs.productFS(name, [_factor_from_text(text) for text in parameters.split('|')])
    if kind == 'union':
        return fs.unionFS(name, [_factor_from_text(text) for text in parameters.split('|')])
    fuzzy_set = _factor_from_text(f'{kind}:{parameters}')
    fuzzy_set.name = name
    return fuzzy_set


def load_fuzzy_variables(fuzzy_variables_printed: str) -> list:
    """
    Load fuzzy variables from a text string representation.

    This function parses a text-based representation of fuzzy variables and constructs
    a list of fuzzyVariable objects with their associated fuzzy sets and membership functions.

    Args:
        fuzzy_variables_printed (str): Text representation of fuzzy variables following
            the ex-fuzzy format. Should contain variable definitions starting with
            '$$$' (for fuzzy variables) or '$Categorical' (for categorical variables),
            followed by fuzzy set definitions with membership function parameters.

    Returns:
        list: List of fuzzyVariable objects containing all parsed linguistic variables
            with their fuzzy sets and membership functions properly configured.

    Raises:
        ValueError: If the text format is invalid or contains unrecognized elements
        TypeError: If membership function parameters cannot be converted to proper types

    Example:
        >>> fvars_text = '''$$$ Linguistic variable: temperature
        ... low;0.0,50.0;trap;0.0,0.0,20.0,30.0
        ... high;0.0,50.0;trap;25.0,35.0,50.0,50.0'''
        >>> fuzzy_vars = load_fuzzy_variables(fvars_text)

    Note:
        The text format supports:
        - Type-1 and Type-2 fuzzy sets (trapezoidal and gaussian)
        - Categorical variables with different data types
        - Variable units specification
        - Multiple membership function types per variable

        Categorical sets are Type-2 once a Type-2 fuzzy set has been read, since
        the categorical lines do not record the fuzzy set type.
    """
    fuzzy_set_type = fs.FUZZY_SETS.t1

    fuzzy_variables = []
    active_linguistic_variables = False
    ordinal_variable = False
    compound_entries = []
    lines = fuzzy_variables_printed.splitlines()
    for line in lines:
        if line.startswith('$$$') or line.startswith('$Fuzzy') or line.startswith('$Categorical'):
            #New linguistic or categorical variable
            if active_linguistic_variables:
                fuzzy_variables.append(fs.fuzzyVariable(linguistic_variable_name, linguistic_var_fuzzy_sets, fvar_units,
                                                        ordinal_conditions=ordinal_variable,
                                                        compound_terms=compound_entries))

            linguistic_var_fuzzy_sets = []
            ordinal_variable = False
            compound_entries = []
            header = line.split(':')
            linguistic_variable_name = header[1].strip()
            fvar_units = header[2].strip() if len(header) > 2 else None

            active_linguistic_variables = True
        elif line == '':
            pass
        elif line == _ORDINAL_LINE:
            ordinal_variable = True
        elif line.startswith(_COMPOUND_PREFIX) and line.count(';') == 2:
            _, compound_name, compound_terms = line.split(';')
            compound_entries.append((compound_name, [int(ix) for ix in compound_terms.split(',')]))
        else:
            processes_line = line.split(';')
            categorical_class = fs.categoricalFS if fuzzy_set_type == fs.FUZZY_SETS.t1 else fs.categoricalIVFS

            if processes_line[0].startswith('Categorical'):
                data_type = processes_line[0].split(' ')[1].strip()
                data_cast_func = float if data_type == 'float' else str

                categories = processes_line[1].split(',')[:-1]
                #We know there is one categorical variable active
                for category in categories:
                    linguistic_var_fuzzy_sets.append(categorical_class(category, data_cast_func(category)))

            else:
                #We know there is one fuzzy variable active
                fields = processes_line
                if len(fields) == 2: # This is a categorical/custom variable
                    name, key_value = fields
                    try:
                        key_value = float(key_value)
                    except ValueError:
                        pass

                    constructed_fs = categorical_class(name, key_value)
                else:
                    name, domain, membership_type, mem1 = fields[:4]
                    if membership_type in _EXACT_KINDS:
                        # Interval, ramp, support and product sets have no domain: ``name;;<kind>;<parameters>``.
                        linguistic_var_fuzzy_sets.append(_exact_set_from_line(name, membership_type, mem1))
                        continue
                    mem = [float(x) for x in mem1.split(',')]
                    domain = [float(x) for x in domain.split(',')]
                    if len(fields) == 4:
                        fuzzy_set_class = fs.gaussianFS if membership_type == 'gauss' else fs.FS
                        constructed_fs = fuzzy_set_class(name, mem, domain)
                    else:
                        fuzzy_set_type = fs.FUZZY_SETS.t2
                        mem2 = [float(x) for x in fields[4].split(',')]
                        height = float(fields[5])
                        fuzzy_set_class = fs.gaussianIVFS if membership_type == 'gauss' else fs.IVFS
                        constructed_fs = fuzzy_set_class(name, mem, mem2, domain, height)

                linguistic_var_fuzzy_sets.append(constructed_fs)

    if active_linguistic_variables:
        object_fvar = fs.fuzzyVariable(linguistic_variable_name, linguistic_var_fuzzy_sets, fvar_units,
                                       ordinal_conditions=ordinal_variable, compound_terms=compound_entries)
        fuzzy_variables.append(object_fvar)

    return fuzzy_variables


def print_fuzzy_variable(fuzzy_variable: fs.fuzzyVariable) -> str:
    """
    Convert a fuzzy variable to its text string representation.

    This function serializes a fuzzyVariable object into a text format that can be
    saved to files and later loaded using load_fuzzy_variables().

    Args:
        fuzzy_variable (fs.fuzzyVariable): The fuzzy variable object to be serialized.
            Should contain properly configured fuzzy sets with membership functions.

    Returns:
        str: Text representation of the fuzzy variable following the ex-fuzzy format.
            Includes variable name, units (if any), and all fuzzy set definitions
            with their membership function parameters.

    Example:
        >>> # For a fuzzy variable with trapezoidal sets
        >>> text = print_fuzzy_variable(temperature_var)
        >>> print(text)
        $$$ Linguistic variable: temperature
        low;0.0,50.0;trap;0.0,0.0,20.0,30.0
        high;0.0,50.0;trap;25.0,35.0,50.0,50.0

    Note:
        The output format varies based on fuzzy set types:
        - Categorical variables use '$Categorical variable:' prefix
        - Regular fuzzy variables use '$$$ Linguistic variable:' prefix
        - A variable with ordinal conditions has the line ``Ordinal conditions`` after its header, and each
          named compound term a line ``Compound;<name>;<term index>,...`` (indexes of the covered terms)
        - Type-2 fuzzy sets include additional parameters for upper membership functions
        - Supports trapezoidal, triangular, and gaussian membership functions
        - A crisp interval set (``fuzzy_sets.intervalFS``) is ``name;;interval;low,high``, with no domain;
          a ramp set ``name;;ramp;center,h,below|above``, a support set ``name;;support;low,high,margin`` and a
          product set ``name;;product;<factor>|<factor>...`` (a union set ``name;;union;<member>|...``), each
          factor or member ``kind:parameters[:domain]``
          (``trap``, ``tri``, ``gauss``, ``cat``, ``interval``, ``ramp`` or ``support``). Floats are written
          exactly.
    """
    if isinstance(fuzzy_variable[0], (fs.categoricalFS, fs.categoricalIVFS)):
        fuzzy_variable_printed = '$Categorical variable: ' + fuzzy_variable.name
        cat_type = 'float' if isinstance(fuzzy_variable[0].category, (int, float, np.number)) else 'str'
        if fuzzy_variable.units is not None:
            fuzzy_variable_printed += ' : ' + fuzzy_variable.units
        fuzzy_variable_printed += '\n'
        fuzzy_variable_printed += _compound_lines(fuzzy_variable)

        fuzzy_variable_printed += 'Categorical ' + cat_type + ';'
        for fuzzy_set in fuzzy_variable:
            fuzzy_variable_printed += fuzzy_set.name + ','
        fuzzy_variable_printed += '\n'
    elif isinstance(fuzzy_variable[0], (fs.intervalFS, fs.rampFS, fs.supportFS, fs.productFS, fs.unionFS)):
        fuzzy_variable_printed = '$$$ Linguistic variable: ' + fuzzy_variable.name
        if fuzzy_variable.units is not None:
            fuzzy_variable_printed += ' : ' + fuzzy_variable.units
        fuzzy_variable_printed += '\n'
        for fuzzy_set in fuzzy_variable.linguistic_variables:
            if not isinstance(fuzzy_set, (fs.intervalFS, fs.rampFS, fs.supportFS, fs.productFS, fs.unionFS)):
                raise ValueError(f'Variable {fuzzy_variable.name} mixes sets without a domain with a '
                                 f'{type(fuzzy_set).__name__}, which the text format does not hold.')
            fuzzy_variable_printed += _exact_set_line(fuzzy_set)
    else:
        fuzzy_variable_printed = '$$$ Linguistic variable: ' + fuzzy_variable.name
        if fuzzy_variable.units is not None:
            fuzzy_variable_printed += ' : ' + fuzzy_variable.units
        fuzzy_variable_printed += '\n'
        if getattr(fuzzy_variable, 'ordinal', False):
            fuzzy_variable_printed += _ORDINAL_LINE + '\n'
        fuzzy_variable_printed += _compound_lines(fuzzy_variable)

        for fuzzy_set in fuzzy_variable.linguistic_variables:
            if isinstance(fuzzy_set, fs.gaussianIVFS):
                fuzzy_variable_printed += fuzzy_set.name + ';' + ','.join([str(x) for x in fuzzy_set.domain]) + ';' + 'gauss;' + ','.join([str(x) for x in fuzzy_set.secondMF_lower]) + ';' + ','.join([str(x) for x in fuzzy_set.secondMF_upper]) + ';' + str(fuzzy_set.lower_height) + '\n'
            elif isinstance(fuzzy_set, fs.IVFS):
                fuzzy_variable_printed += fuzzy_set.name + ';' + ','.join([str(x) for x in fuzzy_set.domain]) + ';' + 'trap;' + ','.join([str(x) for x in fuzzy_set.secondMF_lower]) + ';' + ','.join([str(x) for x in fuzzy_set.secondMF_upper]) + ';' + str(fuzzy_set.lower_height) + '\n'
            elif isinstance(fuzzy_set, fs.gaussianFS):
                fuzzy_variable_printed += fuzzy_set.name + ';' + ','.join([str(x) for x in fuzzy_set.domain]) + ';' + 'gauss;' + ','.join([str(x) for x in fuzzy_set.membership_parameters]) + '\n'
            else:
                fuzzy_variable_printed += fuzzy_set.name + ';' + ','.join([str(x) for x in fuzzy_set.domain]) + ';' + 'trap;' + ','.join([str(x) for x in fuzzy_set.membership_parameters]) + '\n'

    return fuzzy_variable_printed


def save_fuzzy_variables(fuzzy_variables: list) -> str:
    """
    Save multiple fuzzy variables to a text string representation.

    This function serializes a list of fuzzyVariable objects into a single text string
    that can be saved to files and later loaded using load_fuzzy_variables().

    Args:
        fuzzy_variables (list): List of fuzzyVariable objects to be serialized.
            Each variable should contain properly configured fuzzy sets with
            membership functions.

    Returns:
        str: Text representation of all fuzzy variables concatenated with newlines.
            Each variable is separated and formatted according to the ex-fuzzy
            text specification.

    Example:
        >>> variables = [temperature_var, pressure_var, flow_var]
        >>> text = save_fuzzy_variables(variables)
        >>> # Save to file
        >>> with open('fuzzy_vars.txt', 'w') as f:
        ...     f.write(text)

    Note:
        This function calls print_fuzzy_variable() for each variable and concatenates
        the results with newline separators for proper file formatting.
    """
    fuzzy_variables_printed = ''
    for fvar in fuzzy_variables:
        fuzzy_variables_printed += print_fuzzy_variable(fvar) + '\n'

    return fuzzy_variables_printed
