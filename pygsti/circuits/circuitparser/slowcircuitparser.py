""" Native python implementation of a text parser for reading GST input files. """
#***************************************************************************************************
# Copyright 2015, 2019, 2025 National Technology & Engineering Solutions of Sandia, LLC (NTESS).
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights
# in this software.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License.  You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root pyGSTi directory.
#***************************************************************************************************

from pygsti.baseobjs import label as _lbl
from .constants import POVM_TARGET_DEFER
import re as _re
import sys
import warnings as _warnings


# The helpers below are imported by fastcircuitparser.pyx as well; a change here
# changes the Cython parser's behavior too.
_FLOAT_RE = _re.compile(r'^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$')


def _to_int_or_strip(x):
    return int(x) if x.strip().isdigit() else x.strip()


def _parse_arg_token(token: str):
    """Shared argument classifier used by both slow and fast circuit parsers."""
    if len(token) == 0:
        raise ValueError("Empty gate argument in circuit string.")
    if _FLOAT_RE.match(token):
        return float(token)
    return token


def _parse_time_token(token: str) -> float:
    """Shared label-time parser accepting IEEE-754 scientific notation and rejecting negative times."""
    if len(token) == 0 or not _FLOAT_RE.match(token):
        raise ValueError(f"Invalid label time: {token!r}")
    val = float(token)
    if val < 0.0:
        raise ValueError(f"Label time cannot be negative: {val}")
    return val


def _check_no_repeated_spam(lbls_list, exponent: int):
    """Reject repeating prep ('rho...') or POVM ('M...') layers with '^n' (n > 1)."""
    if exponent <= 1:
        return
    for lbl in lbls_list:
        comps = lbl.components if hasattr(lbl, 'components') else (lbl,)
        for c in comps:
            if isinstance(c, _lbl.Label) and c.IS_SIMPLE and isinstance(c.name, str):
                if c.name.startswith('rho') or c.name.startswith('M'):
                    raise ValueError(f"Cannot repeat prep or POVM layer {c!r} with exponent ^{exponent}.")


def _check_sslbls_homogeneous(sslbls):
    """Ensure parsed sslbls on a single label do not mix ints and strs."""
    if len(sslbls) > 1:
        first_is_int = isinstance(sslbls[0], int)
        if any(isinstance(x, int) != first_is_int for x in sslbls[1:]):
            raise ValueError(f"Mixed int/str target labels in single label: {tuple(sslbls)!r}")


def _strip_multops(code):
    """Strip canonical '⋅' (U+22C5) and deprecated '*' multiplication ops (preserving ':*')."""
    if '\u22c5' in code:
        code = code.replace('\u22c5', '')
    if '*' in code:
        out = []
        deprecated_found = False
        for idx, ch in enumerate(code):
            if ch == '*' and (idx == 0 or code[idx - 1] != ':'):
                deprecated_found = True
            else:
                out.append(ch)
        if deprecated_found:
            _warnings.warn(
                "Using '*' as a multiplication operator in circuit strings is deprecated "
                "and will be removed in pyGSTi 0.12; use '⋅' (U+22C5) or omit the operator.",
                DeprecationWarning, stacklevel=3
            )
        code = ''.join(out)
    return code


def _layer_is_canonical(lbls_list):
    """
    True if `Label.with_sorted_inner_labels` would leave this layer's components alone.

    Used to skip the rebuild for layers that are already canonical, which is every
    layer of any circuit string pyGSTi wrote itself.  Only the *outer* order is
    checked: components come from a recursive parse that already canonicalized them.

    Strictly-increasing is the test, not non-decreasing -- duplicate sslbls within a
    layer have no sorted order and must reach `with_sorted_inner_labels` so it can
    raise, as it does for the same circuit built through `Circuit.__init__`.
    """
    prev = None
    for lbl in lbls_list:
        sslbls = lbl.sslbls
        if sslbls is None:
            return True  # unsortable; with_sorted_inner_labels returns self unchanged
        if prev is not None:
            try:
                if not prev < sslbls:
                    return False
            except TypeError:
                return False  # incomparable sslbls; let the sorter raise
        prev = sslbls
    return True


def parse_circuit(code, create_subcircuits=True, integerize_sslbls=True):
    if '@' in code:  # format:  <string>@<line_labels>[@<occurrence_id>]
        code, *extras = code.split('@')
        labels = extras[0].strip("( )")  # remove opening and closing parenthesis
        if len(labels) > 0:
            labels = tuple(x.strip() for x in labels.split(','))
        else:
            labels = ()  # no labels

        if len(extras) > 1:
            occurrence_id = extras[1].strip()
        else:
            occurrence_id = None
    else:
        labels = None
        occurrence_id = None

    compilable_joins_exist = bool('~' in code)
    barrier_joins_exist = bool('|' in code)
    if compilable_joins_exist and barrier_joins_exist:
        raise ValueError("Circuit string '%s' contains both barrier and compilable layer joining!" % code)
    elif compilable_joins_exist: interlayer_marker = '~'
    elif barrier_joins_exist: interlayer_marker = '|'
    else: interlayer_marker = u''  # matches nothing

    result = []; interlayer_marker_inds = []
    if '\u22c5' in code or '*' in code:
        code = _strip_multops(code)
    i = 0; end = len(code); segment = 0

    while i < end:
        if code[i] == interlayer_marker:
            interlayer_marker_inds.append(len(result) - 1); i += 1
            if i == end: break

        lbls_list, i, segment, marker_inds = _get_next_lbls(code, i, end, create_subcircuits, integerize_sslbls,
                                                            segment, interlayer_marker)
        interlayer_marker_inds.extend([len(result) + k for k in marker_inds])
        result.extend(lbls_list)

    # construct list of compile-able circuit layer indices (indices of result)
    if compilable_joins_exist:  # marker is '~', so marker indices == compilable-layer indices
        compilable_indices = tuple(interlayer_marker_inds)
    elif barrier_joins_exist:  # marker is '|', so invert marker indices to get compilable-layer indices
        compilable_indices = tuple(sorted(set(range(len(result))) - set(interlayer_marker_inds)))
    else:
        compilable_indices = None

    return tuple(result), labels, occurrence_id, compilable_indices


def parse_label(code: str, integerize_sslbls=True) -> _lbl.Label:
    create_subcircuits = False
    segment = 0  # segment for gates/instruments vs. preps vs. povms: 0 = *any*
    interlayer_marker = u''  # matches nothing - no interlayer markerg

    lbls_list, _, _, _ = _get_next_lbls(code, 0, len(code), create_subcircuits, integerize_sslbls,
                                        segment, interlayer_marker)
    if len(lbls_list) != 1:
        raise ValueError("Invalid label, could not parse: '%s'" % str(code))
    return lbls_list[0]


def _get_next_lbls(s, start, end, create_subcircuits, integerize_sslbls, segment, interlayer_marker):
    if s[start] == "(":
        i = start + 1
        lbls_list = []; interlayer_marker_inds = []
        while i < end and s[i] != ")":
            if s[i] == interlayer_marker:
                interlayer_marker_inds.append(len(lbls_list) - 1); i += 1
                if i == end or s[i] == ")": break

            lbls, i, segment, _ = _get_next_lbls(s, i, end, create_subcircuits, integerize_sslbls, segment,
                                                 interlayer_marker)  # don't recursively look for interlayer markers
            lbls_list.extend(lbls)

        if i == end: raise ValueError("mismatched parenthesis")
        i += 1
        exponent, i = _parse_exponent(s, i, end)
        _check_no_repeated_spam(lbls_list, exponent)

        if exponent != 1 and len(interlayer_marker_inds) > 0:
            if exponent == 0: interlayer_marker_inds = ()
            else:  # exponent > 1
                base_marker_inds = interlayer_marker_inds[:]  # a new list
                for k in range(1, exponent):
                    offset = len(lbls_list) * k
                    interlayer_marker_inds.extend(map(lambda x: x + offset, base_marker_inds))

        if create_subcircuits:
            if len(lbls_list) == 0:  # special case of {}^power => remain empty
                return [], i, segment, ()
            else:
                tmp = _lbl.Label(lbls_list)  # just for total sslbs - should probably do something faster
                return [_lbl.CircuitLabel('', lbls_list, tmp.sslbls, exponent)], i, segment, ()
        else:
            return lbls_list * exponent, i, segment, interlayer_marker_inds

    elif s[start] == "[":  # layer
        i = start + 1
        lbls_list = []
        while i < end and s[i] != "]":
            lbls, i, segment, _ = _get_next_lbls(s, i, end, True, integerize_sslbls, segment,
                                                 interlayer_marker)  # keep nested (...) as CircuitLabel inside [...]
            lbls_list.extend(lbls)
        if i == end: raise ValueError("mismatched parenthesis")
        i += 1
        exponent, i = _parse_exponent(s, i, end)
        _check_no_repeated_spam(lbls_list, exponent)

        if len(lbls_list) == 0:
            to_exponentiate = _lbl.LabelTupTup(())
        elif len(lbls_list) > 1:
            time = max([getattr(l, "time", 0.0) for l in lbls_list])
            # create a layer label - a label of the labels within square brackets
            to_exponentiate = _lbl.LabelTupTup(tuple(lbls_list)) if (time == 0.0) \
                else _lbl.LabelTupTupWithTime(tuple(lbls_list), time)
            # Canonicalize here rather than leaving it to the caller: `Circuit._fastinit`
            # applies no sort, and io/stdinput.py builds every parsed circuit through it,
            # so source order would otherwise decide equality and hash (issue #757).
            # Must stay in lockstep with fastcircuitparser.pyx.
            if not _layer_is_canonical(lbls_list):
                to_exponentiate = to_exponentiate.with_sorted_inner_labels()
        else:
            to_exponentiate = lbls_list[0]
        return [to_exponentiate] * exponent, i, segment, ()

    else:
        lbls, i, segment = _get_next_simple_lbl(s, start, end, integerize_sslbls, segment)
        exponent, i = _parse_exponent(s, i, end)
        _check_no_repeated_spam(lbls, exponent)
        return lbls * exponent, i, segment, ()


def _get_next_simple_lbl(s, start, end, integerize_sslbls, segment):
    i = start
    c = s[i]
    if segment == 0 and s[i:i + 3] == 'rho':
        i += 3; segment = 1
    elif segment <= 1:
        if (c == 'G' or c == 'I'):
            i += 1; segment = 1
        elif c == 'M':
            i += 1; segment = 2  # marks end - no more labels allowed
        elif c == '{':
            i += 1
            if i < end and s[i] == '}':  # empty-label special case
                i += 1
                return [], i, segment
        else:
            raise ValueError("Invalid prefix at: %s..." % s[i:i + 5])
    else:
        raise ValueError("Invalid prefix at: %s..." % s[i:i + 5])

    if s[start] == '{':
        while i < end and s[i] != '}':
            c = s[i]
            if not ('a' <= c <= 'z' or '0' <= c <= '9' or c == '_' or c == '(' or c == ')'):
                raise ValueError("Invalid character '%s' in gate name: %s..." % (c, s[start - 1:start + 4]))
            i += 1
        if i >= end or s[i] != '}' or start + 1 >= i - 1:
            raise ValueError("Invalid '{' at: %s..." % s[max(0, start - 1):start + 4])
        i += 1
    else:
        while i < end:
            c = s[i]
            if 'a' <= c <= 'z' or '0' <= c <= '9' or c == '_':
                i += 1
            else:
                break
    name = s[start:i]; last = i

    args = []
    while i < end and s[i] == ';':
        i += 1
        last = i
        while i < end:
            c = s[i]
            if 'a' <= c <= 'z' or '0' <= c <= '9' or c == '_' or c == 'Q' or c == '.' or c == '/' or c == '-':
                i += 1
            elif c == '+' and i > last and s[i - 1] in ('e', 'E'):
                i += 1
            else:
                break
        args.append(_parse_arg_token(s[last:i])); last = i

    sslbls = []
    while i < end and s[i] == u':':
        i += 1
        last = i
        if i < end and s[i] == POVM_TARGET_DEFER:
            i += 1
            sslbls.append(POVM_TARGET_DEFER)
            last = i
            continue
        is_int = True
        while i < end:
            c = s[i]
            if u'0' <= c <= u'9':
                i += 1
            elif u'a' <= c <= u'z' or c == u'_':
                # Labels can contain any combination of lowercase letters and underscores.
                i += 1
                is_int = False
            elif c in (u'G', u'M', u'I', u'S'):
                # These reserved characters (all uppercase letters) indicate that we've already
                # seen everything there is to see for the most recent/current label.
                break
            elif last == i and c in (u'Q', u'T', u'L', u'A', u'D'):
                # Labels can start with reserved uppercase letters Q, T, and L, per the 
                # StateSpace documentation. Also added A and D for "auxiliary" or "data" qubits
                # for interfacing with LoQS/futureproofing for QEC
                i += 1
                is_int = False
            elif last == i and u'A' <= c <= u'Z':
                msg = f"Invalid target label: {s[last:i + 1]!r}. Labels can't start with uppercase letters other than Q, T, L, A, and D."
                raise ValueError(msg)
            else:
                break
        if last == i:
            raise ValueError(f"Empty target label after ':' in circuit string at: {s[max(0, last - 4):last + 4]!r}")
        if integerize_sslbls and is_int:
            sslbls.append(int(s[last:i]))
        else:
            sslbls.append(sys.intern(s[last:i]))
        last = i
    _check_sslbls_homogeneous(sslbls)

    if i < end and s[i] == '!':
        i += 1
        last = i
        while i < end:
            c = s[i]
            if '0' <= c <= '9' or c == '.' or c == 'e' or c == 'E':
                i += 1
            elif c in ('+', '-') and (i == last or s[i - 1] in ('e', 'E')):
                i += 1
            else:
                break
        time = _parse_time_token(s[last:i])
    else:
        time = 0.0

    if len(args) == 0:
        if len(sslbls) == 0:
            return [_lbl.LabelStr(name, time)], i, segment
        elif time == 0.0:
            return [_lbl.LabelTup((name,) + tuple(sslbls))], i, segment
        else:
            return [_lbl.LabelTupWithTime((name,) + tuple(sslbls), time)], i, segment
    else:
        return [_lbl.LabelTupWithArgs((name, 2 + len(args)) + tuple(args) + tuple(sslbls), time)], i, segment


def _parse_exponent(s, i, end):
    #z = re.match("\^([0-9]+)", s[i:end])
    exponent = 1
    if i < end and s[i] == '^':
        i += 1
        last = i
        while i < end:
            c = s[i]
            if '0' <= c <= '9':
                i += 1
            else:
                break
        exponent = int(s[last:i])
    return exponent, i
