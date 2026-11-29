// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pinned reference's function, operator, cast and type inventory, and
//! PostgreSQL's overload resolution over it.
//!
//! The inventory is the capture stored in
//! `tests/fixtures/reference-catalog/catalog.json`, checked against its
//! manifest's SHA-256 on load. Type names are PostgreSQL `format_type` text.
//! Resolution follows PostgreSQL's `func_get_detail` over a path of the
//! reference's schemas (one schema for a qualified name, the caller's
//! effective search path otherwise): candidates by name and argument count
//! (default arguments and variadic expansion included, a same-schema
//! duplicate argument list is ambiguous, an earlier schema of the path hides
//! a later one), an exact match, the one-argument call
//! named for a type that reads as a cast, then the candidates every input
//! coerces to implicitly, then `func_select_candidate`'s heuristics.
//! Domains, array inputs and records are outside the inputs the frontend
//! supplies. Polymorphic parameters accept any non-array input (`anyarray`
//! an array input), the `anyelement` and `anynonarray` positions of one
//! candidate take one type, and its `anycompatible` positions take types
//! with a common type.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

const PAYLOAD: &str = include_str!("../tests/fixtures/reference-catalog/catalog.json");
const MANIFEST: &str = include_str!("../tests/fixtures/reference-catalog/manifest.json");

/// The type of an untyped literal or NULL.
pub(crate) const UNKNOWN: &str = "unknown";
const ANY: &str = "\"any\"";
const INTERNAL: &str = "internal";
const STRING_CATEGORY: char = 'S';

/// `[schema, name, routine kind, defaults, variadic element, argument types, direct arguments,
/// result type, returns a set]`.
type FunctionRow = (
    String,
    String,
    String,
    usize,
    Option<String>,
    Vec<String>,
    usize,
    String,
    bool,
);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    schemas: Vec<String>,
    postgis_schema: String,
    functions: Vec<FunctionRow>,
    /// `[schema, name, left type, right type, result type]`.
    operators: Vec<(String, String, String, String, String)>,
    /// `[source, target, castcontext, castmethod, cast function]`.
    casts: Vec<(String, String, String, String, Option<String>)>,
    /// `[format_type, typcategory, typispreferred, schema, typname]`.
    types: Vec<(String, String, bool, String, String)>,
}

/// What a routine is: a plain function, an aggregate, an ordered-set or
/// hypothetical-set aggregate (called with WITHIN GROUP) or a window
/// function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoutineKind {
    Function,
    Aggregate,
    OrderedSet {
        direct: usize,
        variadic_direct: bool,
        hypothetical: bool,
    },
    Window,
}

#[derive(Debug)]
struct Signature {
    schema: usize,
    kind: RoutineKind,
    defaults: usize,
    variadic: Option<String>,
    args: Vec<String>,
    /// The result type; `None` for a set-returning function.
    result: Option<String>,
}

impl RoutineKind {
    /// Whether the ordered-set call splits its supplied arguments as the
    /// aggregate declares, including paired hypothetical variadic arguments.
    pub(crate) fn accepts_direct_arguments(self, supplied: usize, ordering: usize) -> bool {
        match self {
            Self::OrderedSet {
                direct,
                variadic_direct: false,
                ..
            } => supplied == direct,
            Self::OrderedSet {
                direct,
                variadic_direct: true,
                hypothetical,
            } => supplied >= direct && (!hypothetical || supplied - direct + 1 == ordering),
            _ => true,
        }
    }
}

/// The overload PostgreSQL chose: its kind, its declared argument types,
/// the parameter type at each supplied argument position and its result
/// type (`None` for a set-returning function).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Chosen<'a> {
    pub kind: RoutineKind,
    pub declared: &'a [String],
    pub params: Vec<&'a str>,
    pub result: Option<&'a str>,
}

/// The outcome of resolving one call.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Resolution<'a> {
    Unique(Chosen<'a>),
    /// No unique best candidate: SQLSTATE 42725.
    Ambiguous,
    /// No candidate the inputs coerce to: SQLSTATE 42883.
    Undefined,
    /// A one-argument call named for a type that PostgreSQL reads as a cast
    /// of its input to that type, not as a function call.
    Coercion,
}

/// The outcome of `select_common_type` over a construct's values.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CommonType<'t> {
    Chosen(&'t str),
    /// Two values of different type categories, the choice so far and the
    /// value that breaks it: SQLSTATE 42804.
    Unmatched(&'t str, &'t str),
    /// A value with no implicit cast to the chosen type, and that type:
    /// SQLSTATE 42846.
    Unconverted(&'t str, &'t str),
}

#[derive(Debug)]
pub(crate) struct ReferenceCatalog {
    schemas: Vec<String>,
    postgis_schema: String,
    functions: BTreeMap<String, Vec<Signature>>,
    operators: BTreeMap<String, Vec<Signature>>,
    implicit: BTreeSet<(String, String)>,
    /// The `(source, target)` casts of context implicit or assignment.
    assignment: BTreeSet<(String, String)>,
    /// `(source, target)` to `pg_cast.castmethod` and the cast function's
    /// `regprocedure` text.
    casts: BTreeMap<(String, String), (char, Option<String>)>,
    types: BTreeMap<String, (char, bool)>,
    /// `(schema position, typname)` to the type's `format_type` name.
    typnames: BTreeMap<(usize, String), String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CatalogError {
    Json,
    Shape,
    Integrity,
}

struct Candidate<'a> {
    kind: RoutineKind,
    declared: &'a [String],
    result: Option<&'a str>,
    schema: usize,
    variadic: bool,
    ambiguous: bool,
    params: Vec<&'a str>,
}

impl ReferenceCatalog {
    pub(crate) fn from_json(payload: &str, manifest: &str) -> Result<Self, CatalogError> {
        let manifest: serde_json::Value =
            serde_json::from_str(manifest).map_err(|_| CatalogError::Json)?;
        if manifest["sha256"]["catalog.json"].as_str()
            != Some(format!("{:x}", Sha256::digest(payload)).as_str())
        {
            return Err(CatalogError::Integrity);
        }
        let capture: Capture = serde_json::from_str(payload).map_err(|_| CatalogError::Json)?;
        let schema = |name: &str| capture.schemas.iter().position(|s| s == name);
        if capture.schemas.first().map(String::as_str) != Some("pg_catalog")
            || schema(&capture.postgis_schema).is_none()
        {
            return Err(CatalogError::Shape);
        }
        let mut functions: BTreeMap<String, Vec<Signature>> = BTreeMap::new();
        for (namespace, name, kind, defaults, variadic, args, direct, result, set) in
            capture.functions
        {
            let kind = match kind.as_str() {
                "f" => RoutineKind::Function,
                "a" => RoutineKind::Aggregate,
                "o" | "h" => RoutineKind::OrderedSet {
                    direct,
                    variadic_direct: variadic.is_some() && direct == args.len(),
                    hypothetical: kind == "h",
                },
                "w" => RoutineKind::Window,
                _ => return Err(CatalogError::Shape),
            };
            if defaults > args.len() || direct > args.len() || variadic.is_some() && args.is_empty()
            {
                return Err(CatalogError::Shape);
            }
            functions.entry(name).or_default().push(Signature {
                schema: schema(&namespace).ok_or(CatalogError::Shape)?,
                kind,
                defaults,
                variadic,
                args,
                result: (!set).then_some(result),
            });
        }
        let mut operators: BTreeMap<String, Vec<Signature>> = BTreeMap::new();
        for (namespace, name, left, right, result) in capture.operators {
            operators.entry(name).or_default().push(Signature {
                schema: schema(&namespace).ok_or(CatalogError::Shape)?,
                kind: RoutineKind::Function,
                defaults: 0,
                variadic: None,
                args: vec![left, right],
                result: Some(result),
            });
        }
        let mut types = BTreeMap::new();
        let mut typnames = BTreeMap::new();
        for (name, category, preferred, namespace, typname) in capture.types {
            let mut chars = category.chars();
            let (Some(category), None) = (chars.next(), chars.next()) else {
                return Err(CatalogError::Shape);
            };
            let namespace = schema(&namespace).ok_or(CatalogError::Shape)?;
            typnames.insert((namespace, typname), name.clone());
            types.insert(name, (category, preferred));
        }
        let mut implicit = BTreeSet::new();
        let mut assignment = BTreeSet::new();
        let mut casts = BTreeMap::new();
        for (source, target, context, method, function) in capture.casts {
            let method = match method.as_str() {
                "f" => 'f',
                "b" => 'b',
                "i" => 'i',
                _ => return Err(CatalogError::Shape),
            };
            match context.as_str() {
                "i" => {
                    implicit.insert((source.clone(), target.clone()));
                    assignment.insert((source.clone(), target.clone()));
                }
                "a" => {
                    assignment.insert((source.clone(), target.clone()));
                }
                "e" => {}
                _ => return Err(CatalogError::Shape),
            }
            if (method == 'f') != function.is_some() {
                return Err(CatalogError::Shape);
            }
            casts.insert((source, target), (method, function));
        }
        Ok(Self {
            schemas: capture.schemas,
            postgis_schema: capture.postgis_schema,
            functions,
            operators,
            implicit,
            assignment,
            casts,
            types,
            typnames,
        })
    }

    /// `pg_catalog`, the schema PostgreSQL searches first unless a search
    /// path places it.
    pub(crate) fn system_schema(&self) -> &str {
        &self.schemas[0]
    }

    /// The schema holding the spatial extension's types and
    /// routines.
    pub(crate) fn postgis_schema(&self) -> &str {
        &self.postgis_schema
    }

    /// The reference's own search path: every captured schema, in order.
    pub(crate) fn search_path(&self) -> Vec<&str> {
        self.schemas.iter().map(String::as_str).collect()
    }

    /// The `format_type` name of the type PostgreSQL finds for `typname`
    /// on `path`: the first schema of `path` that declares it.
    pub(crate) fn type_named(&self, path: &[&str], typname: &str) -> Option<&str> {
        path.iter().find_map(|schema| {
            let position = self.schemas.iter().position(|s| s == schema)?;
            self.typnames
                .get(&(position, typname.to_owned()))
                .map(String::as_str)
        })
    }

    /// Whether `coerce_to_boolean` accepts a value of type `input`: boolean,
    /// an untyped literal, or a type with an implicit or assignment cast to
    /// boolean; `None` for a type the inventory does not describe.
    pub(crate) fn coerces_to_boolean(&self, input: &str) -> Option<bool> {
        const BOOLEAN: &str = "boolean";
        if input == BOOLEAN || input == UNKNOWN {
            return Some(true);
        }
        self.types.contains_key(input).then(|| {
            self.assignment
                .contains(&(input.to_owned(), BOOLEAN.to_owned()))
        })
    }

    /// Whether an untyped string literal coerced to `ty` keeps its text
    /// unread: `ty` is a string-category type, `unknown` or `"any"`.
    /// `Some(false)` for another described type, whose input function reads
    /// the text; `None` for a polymorphic or undescribed type.
    pub(crate) fn keeps_literal_text(&self, ty: &str) -> Option<bool> {
        if ty == UNKNOWN || ty == ANY {
            return Some(true);
        }
        if polymorphic(ty).is_some() {
            return None;
        }
        Some(self.category(ty).0? == STRING_CATEGORY)
    }

    /// Whether a value of type `from` casts explicitly to `to`
    /// (`find_coercion_pathway`): the same type, an untyped literal, a
    /// `pg_cast` entry, or I/O conversion to or from a string-category type;
    /// `None` for a type the inventory does not describe.
    pub(crate) fn casts_explicitly(&self, from: &str, to: &str) -> Option<bool> {
        if from == to || from == UNKNOWN {
            return Some(true);
        }
        let (Some(from_category), Some(to_category)) = (self.category(from).0, self.category(to).0)
        else {
            return None;
        };
        Some(
            self.casts.contains_key(&(from.to_owned(), to.to_owned()))
                || from_category == STRING_CATEGORY
                || to_category == STRING_CATEGORY,
        )
    }

    /// PostgreSQL's `select_common_type` over `inputs`, in the order the
    /// construct lists them, followed by `coerce_to_common_type` of each
    /// input; `None` when an input is a type the inventory does not describe.
    pub(crate) fn select_common_type<'t>(&self, inputs: &[&'t str]) -> Option<CommonType<'t>> {
        let implicit =
            |from: &str, to: &str| self.implicit.contains(&(from.to_owned(), to.to_owned()));
        let mut chosen: Option<(&'t str, Option<char>, bool)> = None;
        for input in inputs.iter().copied().filter(|input| *input != UNKNOWN) {
            if !self.types.contains_key(input) {
                return None;
            }
            let (category, preferred) = self.category(input);
            match chosen {
                None => chosen = Some((input, category, preferred)),
                Some((current, ..)) if current == input => {}
                Some((current, current_category, _)) if current_category != category => {
                    return Some(CommonType::Unmatched(current, input));
                }
                Some((current, _, current_preferred)) => {
                    if !current_preferred && implicit(current, input) && !implicit(input, current) {
                        chosen = Some((input, category, preferred));
                    }
                }
            }
        }
        let Some((chosen, ..)) = chosen else {
            return Some(CommonType::Chosen("text"));
        };
        Some(
            match inputs
                .iter()
                .find(|input| **input != UNKNOWN && **input != chosen && !implicit(input, chosen))
            {
                Some(input) => CommonType::Unconverted(input, chosen),
                None => CommonType::Chosen(chosen),
            },
        )
    }

    /// The result type every binary operator `name` in a schema of `path`
    /// returns, when they agree.
    pub(crate) fn operator_result(&self, path: &[&str], name: &str) -> Option<&str> {
        let mut results = self
            .named(self.operators.get(name), path)
            .into_iter()
            .map(|(_, signature)| signature.result.as_deref());
        let first = results.next()??;
        results.all(|result| result == Some(first)).then_some(first)
    }

    /// Whether the reference defines a function, aggregate or window
    /// function `name` in a schema of `path`.
    pub(crate) fn defines_function(&self, path: &[&str], name: &str) -> bool {
        !self.named(self.functions.get(name), path).is_empty()
    }

    /// Whether the reference defines a binary operator `name` in a schema of
    /// `path`.
    pub(crate) fn defines_operator(&self, path: &[&str], name: &str) -> bool {
        !self.named(self.operators.get(name), path).is_empty()
    }

    /// Whether an overload of the function `name` takes `ty` as an argument.
    pub(crate) fn has_function_taking(&self, name: &str, ty: &str) -> bool {
        takes(self.functions.get(name), ty)
    }

    /// Whether an overload of the binary operator `name` takes `ty` as an
    /// operand.
    pub(crate) fn has_operator_taking(&self, name: &str, ty: &str) -> bool {
        takes(self.operators.get(name), ty)
    }

    /// The signatures of `name` in a schema of `path`, each with its
    /// schema's position in `path`.
    fn named<'a>(
        &self,
        signatures: Option<&'a Vec<Signature>>,
        path: &[&str],
    ) -> Vec<(usize, &'a Signature)> {
        signatures
            .into_iter()
            .flatten()
            .filter_map(|signature| {
                let schema = self.schemas[signature.schema].as_str();
                path.iter()
                    .position(|entry| *entry == schema)
                    .map(|position| (position, signature))
            })
            .collect()
    }

    /// PostgreSQL's resolution of `name(inputs)` over the schemas of `path`.
    pub(crate) fn resolve_function(
        &self,
        path: &[&str],
        name: &str,
        inputs: &[&str],
    ) -> Resolution<'_> {
        let signatures = self.named(self.functions.get(name), path);
        let candidates = candidates(&signatures, inputs.len());
        if let [input] = inputs {
            if !candidates
                .iter()
                .any(|candidate| candidate.params == inputs)
                && self.reads_as_coercion(path, name, input)
            {
                return Resolution::Coercion;
            }
        }
        self.resolve(candidates, inputs)
    }

    /// `func_get_detail`'s type-coercion form: `name(input)` with `name` the
    /// `typname` of a type in a schema of `path` (`FuncNameAsType`) is a cast
    /// when the input is an untyped literal or the explicit coercion
    /// relabels the input or goes through text I/O.
    fn reads_as_coercion(&self, path: &[&str], name: &str, input: &str) -> bool {
        let Some(target) = self.type_named(path, name) else {
            return false;
        };
        if input == UNKNOWN || input == target {
            return true;
        }
        match self.casts.get(&(input.to_owned(), target.to_owned())) {
            Some((method, _)) => *method != 'f',
            None => {
                self.category(target).0 == Some(STRING_CATEGORY)
                    || self.category(input).0 == Some(STRING_CATEGORY)
            }
        }
    }

    /// PostgreSQL's resolution of the binary operator `left name right` over
    /// the schemas of `path`.
    pub(crate) fn resolve_operator(
        &self,
        path: &[&str],
        name: &str,
        left: &str,
        right: &str,
    ) -> Resolution<'_> {
        let signatures = self.named(self.operators.get(name), path);
        let candidates = candidates(&signatures, 2);
        // binary_oper_exact: one unknown input takes the other's type.
        let known = match (left, right) {
            (UNKNOWN, known) | (known, UNKNOWN) if known != UNKNOWN => Some(known),
            _ => None,
        };
        if let Some(known) = known {
            if let Some(exact) = candidates
                .iter()
                .find(|candidate| candidate.params == [known, known])
            {
                return chosen(exact);
            }
        }
        self.resolve(candidates, &[left, right])
    }

    fn resolve<'a>(&self, candidates: Vec<Candidate<'a>>, inputs: &[&str]) -> Resolution<'a> {
        if candidates.is_empty() {
            return Resolution::Undefined;
        }
        if let Some(exact) = candidates
            .iter()
            .find(|candidate| candidate.params == inputs)
        {
            return chosen(exact);
        }
        let matching: Vec<_> = candidates
            .into_iter()
            .filter(|candidate| self.coerces(inputs, &candidate.params))
            .collect();
        match matching.len() {
            0 => Resolution::Undefined,
            1 => chosen(&matching[0]),
            _ => match self.select(matching, inputs) {
                Some(candidate) => chosen(&candidate),
                None => Resolution::Ambiguous,
            },
        }
    }

    /// The type of the value a call that resolved to `chosen` returns: its
    /// result type, unless it returns a set or a pseudo-type (a polymorphic,
    /// `record`, `void` or `internal` result).
    pub(crate) fn value_result<'a>(&self, chosen: &Chosen<'a>) -> Option<&'a str> {
        chosen.result.filter(|result| {
            self.category(result)
                .0
                .is_some_and(|category| category != 'P')
        })
    }

    fn category(&self, name: &str) -> (Option<char>, bool) {
        self.types
            .get(name)
            .map_or((None, false), |(category, preferred)| {
                (Some(*category), *preferred)
            })
    }

    /// `can_coerce_type` with `COERCION_IMPLICIT`, with
    /// `check_generic_type_consistency` over the polymorphic positions.
    fn coerces(&self, inputs: &[&str], params: &[&str]) -> bool {
        let mut element: Option<&str> = None;
        let mut compatible: Vec<&str> = vec![];
        for (input, param) in inputs.iter().zip(params) {
            if input == param || *param == ANY {
                continue;
            }
            if let Some(polymorphic) = polymorphic(param) {
                let array = input.ends_with("[]");
                let accepted = match polymorphic {
                    Polymorphic::Array => *input == UNKNOWN || array,
                    Polymorphic::Element => {
                        if *input != UNKNOWN {
                            if element.is_some_and(|element| element != *input) {
                                return false;
                            }
                            element = Some(input);
                        }
                        true
                    }
                    Polymorphic::NonArray => {
                        if *input != UNKNOWN {
                            if array || element.is_some_and(|element| element != *input) {
                                return false;
                            }
                            element = Some(input);
                        }
                        true
                    }
                    Polymorphic::Compatible => {
                        if *input != UNKNOWN {
                            compatible.push(input);
                        }
                        !array
                    }
                    Polymorphic::Other => *input == UNKNOWN,
                };
                if accepted {
                    continue;
                }
                return false;
            }
            // An untyped literal coerces to every type but `internal`.
            if *input == UNKNOWN && *param != INTERNAL
                || self
                    .implicit
                    .contains(&((*input).to_owned(), (*param).to_owned()))
            {
                continue;
            }
            return false;
        }
        compatible.is_empty() || self.common_type(&compatible).is_some()
    }

    /// The type `anycompatible` inputs share, as `select_common_type_from_oids`
    /// chooses it (`select_common_type`); `None` when the categories differ,
    /// an input does not cast implicitly to the choice
    /// (`verify_common_type_from_oids`) or the inventory does not describe
    /// an input.
    fn common_type<'t>(&self, inputs: &[&'t str]) -> Option<&'t str> {
        match self.select_common_type(inputs)? {
            CommonType::Chosen(chosen) => Some(chosen),
            CommonType::Unmatched(..) | CommonType::Unconverted(..) => None,
        }
    }

    /// `func_select_candidate`: `None` when no unique best candidate remains.
    fn select<'a>(
        &self,
        mut candidates: Vec<Candidate<'a>>,
        inputs: &[&str],
    ) -> Option<Candidate<'a>> {
        let known = |index: usize| inputs[index] != UNKNOWN;
        // Most exact matches at known inputs; keep all when none match.
        candidates = keep_best(candidates, |candidate| {
            (0..inputs.len())
                .filter(|&i| known(i) && candidate.params[i] == inputs[i])
                .count()
        });
        if candidates.len() == 1 {
            return candidates.pop();
        }
        // Exact or preferred-in-the-input's-category types where coercion
        // is required.
        let slot: Vec<_> = inputs.iter().map(|input| self.category(input).0).collect();
        candidates = keep_best(candidates, |candidate| {
            (0..inputs.len())
                .filter(|&i| {
                    known(i) && {
                        let (category, preferred) = self.category(candidate.params[i]);
                        candidate.params[i] == inputs[i]
                            || preferred && category.is_some() && category == slot[i]
                    }
                })
                .count()
        });
        if candidates.len() == 1 {
            return candidates.pop();
        }
        let unknowns = (0..inputs.len()).filter(|&i| !known(i)).count();
        if unknowns == 0 {
            return None;
        }
        // A category for each unknown input: STRING when any candidate takes
        // one, else the one all candidates agree on.
        let mut resolved = true;
        let mut slots = vec![(None, false); inputs.len()];
        for i in (0..inputs.len()).filter(|&i| !known(i)) {
            let mut slot: Option<(Option<char>, bool)> = None;
            let mut conflict = false;
            for candidate in &candidates {
                let (category, preferred) = self.category(candidate.params[i]);
                match &mut slot {
                    None => slot = Some((category, preferred)),
                    Some((current, has_preferred)) if *current == category => {
                        *has_preferred |= preferred
                    }
                    Some(current) => {
                        if category == Some(STRING_CATEGORY) {
                            *current = (category, preferred);
                        } else {
                            conflict = true;
                        }
                    }
                }
            }
            let slot = slot.expect("at least two candidates");
            if conflict && slot.0 != Some(STRING_CATEGORY) {
                resolved = false;
                break;
            }
            slots[i] = slot;
        }
        if resolved {
            let kept: Vec<_> = (0..candidates.len())
                .filter(|&c| {
                    (0..inputs.len()).filter(|&i| !known(i)).all(|i| {
                        let (category, preferred) = self.category(candidates[c].params[i]);
                        category == slots[i].0 && (preferred || !slots[i].1)
                    })
                })
                .collect();
            if !kept.is_empty() {
                let mut index = 0;
                candidates.retain(|_| {
                    index += 1;
                    kept.contains(&(index - 1))
                });
            }
            if candidates.len() == 1 {
                return candidates.pop();
            }
        }
        // Last gasp: one known type shared by every known input stands in
        // for the unknown inputs.
        if unknowns < inputs.len() {
            let mut known_types = inputs.iter().filter(|input| **input != UNKNOWN);
            let first = *known_types.next().expect("a known input");
            if known_types.all(|input| *input == first) {
                let assumed = vec![first; inputs.len()];
                let mut matching = candidates
                    .into_iter()
                    .filter(|candidate| self.coerces(&assumed, &candidate.params));
                let only = matching.next()?;
                return matching.next().is_none().then_some(only);
            }
        }
        None
    }
}

fn takes(signatures: Option<&Vec<Signature>>, ty: &str) -> bool {
    signatures.into_iter().flatten().any(|signature| {
        signature.args.iter().any(|arg| arg == ty) || signature.variadic.as_deref() == Some(ty)
    })
}

fn chosen<'a>(candidate: &Candidate<'a>) -> Resolution<'a> {
    if candidate.ambiguous {
        return Resolution::Ambiguous;
    }
    Resolution::Unique(Chosen {
        kind: candidate.kind,
        declared: candidate.declared,
        params: candidate.params.clone(),
        result: candidate.result,
    })
}

/// Keep the candidates with the highest `score`.
fn keep_best<'a>(
    candidates: Vec<Candidate<'a>>,
    score: impl Fn(&Candidate<'a>) -> usize,
) -> Vec<Candidate<'a>> {
    let best = candidates.iter().map(&score).max().unwrap_or(0);
    candidates
        .into_iter()
        .filter(|candidate| score(candidate) == best)
        .collect()
}

enum Polymorphic {
    Array,
    Element,
    NonArray,
    Compatible,
    Other,
}

fn polymorphic(name: &str) -> Option<Polymorphic> {
    Some(match name {
        "anyarray" | "anycompatiblearray" => Polymorphic::Array,
        "anyelement" => Polymorphic::Element,
        "anynonarray" => Polymorphic::NonArray,
        "anycompatible" | "anycompatiblenonarray" => Polymorphic::Compatible,
        "anyenum"
        | "anyrange"
        | "anymultirange"
        | "anycompatiblerange"
        | "anycompatiblemultirange" => Polymorphic::Other,
        _ => return None,
    })
}

/// `FuncnameGetCandidates`: the signatures callable with `nargs` arguments,
/// with their parameter types at the supplied positions.
fn candidates<'a>(signatures: &[(usize, &'a Signature)], nargs: usize) -> Vec<Candidate<'a>> {
    let mut found: Vec<Candidate<'a>> = vec![];
    for &(schema, signature) in signatures {
        let total = signature.args.len();
        let (params, variadic) = match &signature.variadic {
            Some(element) if nargs >= total => {
                let fixed = signature.args[..total - 1].iter().map(String::as_str);
                let repeated = std::iter::repeat(element.as_str()).take(nargs - (total - 1));
                (fixed.chain(repeated).collect::<Vec<_>>(), true)
            }
            _ if nargs <= total && nargs + signature.defaults >= total => (
                signature.args[..nargs].iter().map(String::as_str).collect(),
                false,
            ),
            _ => continue,
        };
        let candidate = Candidate {
            kind: signature.kind,
            declared: &signature.args,
            result: signature.result.as_deref(),
            schema,
            variadic,
            ambiguous: false,
            params,
        };
        match found
            .iter_mut()
            .find(|prior| prior.params == candidate.params)
        {
            None => found.push(candidate),
            Some(prior) if prior.schema != candidate.schema => {
                if candidate.schema < prior.schema {
                    *prior = candidate;
                }
            }
            Some(prior) if prior.variadic != candidate.variadic => {
                if prior.variadic {
                    *prior = candidate;
                }
            }
            Some(prior) => prior.ambiguous = true,
        }
    }
    found
}

/// The pinned reference's inventory.
pub(crate) fn reference_catalog() -> Result<&'static ReferenceCatalog, CatalogError> {
    static CATALOG: OnceLock<Result<ReferenceCatalog, CatalogError>> = OnceLock::new();
    CATALOG
        .get_or_init(|| ReferenceCatalog::from_json(PAYLOAD, MANIFEST))
        .as_ref()
        .map_err(|error| *error)
}

#[cfg(test)]
#[path = "../tests/support/reference_probes.rs"]
mod reference_probes;

#[cfg(test)]
mod tests {
    use super::reference_probes::reference_probes;
    use super::*;

    #[test]
    fn the_stored_inventory_loads_and_a_changed_byte_fails_closed() {
        let catalog = reference_catalog().expect("stored inventory");
        assert!(catalog.has_function_taking("st_area", "geometry"));
        let changed = PAYLOAD.replacen("st_area", "st_arex", 1);
        assert_eq!(
            ReferenceCatalog::from_json(&changed, MANIFEST).unwrap_err(),
            CatalogError::Integrity
        );
    }

    impl ReferenceCatalog {
        /// The cast functions PostgreSQL applies to `inputs` bound to
        /// `params`: an `anycompatible` position casts to the common type of
        /// the typed `anycompatible` inputs, other polymorphic and `"any"`
        /// positions take their input as it is, and an untyped literal
        /// becomes a constant of its parameter's type.
        fn implicit_cast_functions(&self, inputs: &[&str], params: &[&str]) -> Vec<&str> {
            let compatible: Vec<&str> = inputs
                .iter()
                .zip(params)
                .filter(|(input, param)| {
                    **input != UNKNOWN
                        && matches!(polymorphic(param), Some(Polymorphic::Compatible))
                })
                .map(|(input, _)| *input)
                .collect();
            let common = self.common_type(&compatible);
            inputs
                .iter()
                .zip(params)
                .filter_map(|(input, param)| {
                    let target = match polymorphic(param) {
                        Some(Polymorphic::Compatible) => common?,
                        Some(_) => return None,
                        None if *param == ANY => return None,
                        None => *param,
                    };
                    if *input == UNKNOWN || *input == target {
                        return None;
                    }
                    let (_, function) =
                        self.casts.get(&((*input).to_owned(), target.to_owned()))?;
                    function.as_deref()
                })
                .collect()
        }
    }

    /// The probe value's input type: `b` is bytea, `g` geometry, `NULL::t`
    /// is `t` and an untyped `NULL` unknown.
    fn input(argument: &str) -> &str {
        match argument {
            "b" => "bytea",
            "g" => "geometry",
            "NULL" => UNKNOWN,
            typed => typed.strip_prefix("NULL::").expect("probe argument"),
        }
    }

    /// The operator and operands of the probe expression
    /// `(<left> <operator> <right>)`, where an operand is a probe value or
    /// a parenthesized operator expression.
    fn operator_expression(expression: &str) -> Option<(&str, &str, &str)> {
        let inner = expression.strip_prefix('(')?.strip_suffix(')')?;
        let start = if inner.starts_with('(') {
            let mut depth = 0;
            let close = inner.find(|c: char| {
                depth += match c {
                    '(' => 1,
                    ')' => -1,
                    _ => 0,
                };
                depth == 0
            })?;
            close + 1 + inner[close + 1..].find(|c: char| c != ' ')?
        } else {
            inner.find(|c: char| " +-*/<>=~!@#%^&|`?".contains(c) && c != ' ')?
        };
        let end = start + inner[start..].find(' ')?;
        Some((
            &inner[start..end],
            inner[..start].trim_end(),
            inner[end..].trim_start(),
        ))
    }

    /// An argument's input type and the routines it names, or the
    /// resolution that rejects it: a probe value, or an operator expression
    /// over probe values, which takes the chosen operator's result type.
    fn argument<'a>(
        catalog: &'a ReferenceCatalog,
        argument: &'a str,
    ) -> Result<(&'a str, Vec<String>), Resolution<'a>> {
        let Some((name, left, right)) = operator_expression(argument) else {
            return Ok((input(argument), vec![]));
        };
        let inputs = [input(left), input(right)];
        match catalog.resolve_operator(&catalog.search_path(), name, inputs[0], inputs[1]) {
            Resolution::Unique(chosen) => {
                let mut names: Vec<String> = catalog
                    .implicit_cast_functions(&inputs, &chosen.params)
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                names.push(format!("{name}({})", chosen.declared.join(",")));
                Ok((chosen.result.expect("operator result"), names))
            }
            rejected => Err(rejected),
        }
    }

    /// Every call the reference resolved, rejected as ambiguous or as
    /// undefined while the generator probed it resolves the same way here.
    /// A rejection raised after resolution (a call form the routine kind
    /// does not take, a value the chosen overload rejects) says the call
    /// resolved; a plain call's 42809 resolved to a window function, an
    /// ordered-set aggregate or a parameterless aggregate.
    #[test]
    fn resolution_matches_every_reference_probe() {
        let catalog = reference_catalog().expect("stored inventory");
        let probes = reference_probes();
        let (mut compared, mut differ) = (0, Vec::new());
        for probe in &probes {
            let call = probe["call"].as_str().unwrap();
            let sqlstate = probe["sqlstate"].as_str();
            // The grammar reads the text as a special form (`JSON(expr)`,
            // `EXTRACT`, a type constructor), not a function call, in the
            // reference and in the frontend's parser.
            if sqlstate == Some("42601") || call.starts_with("json(") {
                continue;
            }
            // A construct's analysis is the SQL frontend's
            // (`tests/frontend/unadmitted_functions.rs` replays it).
            if probe.get("construct").is_some() {
                continue;
            }
            let form = probe["form"].as_str();
            if form == Some("WITHIN GROUP ERROR") {
                // The frontend rejects the ordering operand before overload resolution.
                continue;
            }
            let mut named = vec![];
            let (name, inputs, resolution) = if let Some((left, rest)) =
                call.split_once(" OPERATOR(")
            {
                let (operator, right) = rest.split_once(") ").unwrap();
                let (schema, name) = operator.rsplit_once('.').unwrap();
                let inputs = vec![input(left), input(right)];
                let resolution = catalog.resolve_operator(&[schema], name, inputs[0], inputs[1]);
                (name.to_owned(), inputs, resolution)
            } else if let Some((name, left, right)) = operator_expression(call) {
                match (argument(catalog, left), argument(catalog, right)) {
                    (Ok((left, left_names)), Ok((right, right_names))) => {
                        named.extend(left_names);
                        named.extend(right_names);
                        let resolution =
                            catalog.resolve_operator(&catalog.search_path(), name, left, right);
                        (name.to_owned(), vec![left, right], resolution)
                    }
                    (Err(rejected), _) | (_, Err(rejected)) => (name.to_owned(), vec![], rejected),
                }
            } else {
                let (name, arguments) = call.strip_suffix(')').unwrap().split_once('(').unwrap();
                let name = name.strip_prefix('"').map_or(name.to_owned(), |quoted| {
                    quoted.strip_suffix('"').unwrap().replace("\"\"", "\"")
                });
                let arguments: Result<Vec<_>, _> = arguments
                    .split(", ")
                    .filter(|argument| !argument.is_empty())
                    .map(|text| argument(catalog, text))
                    .collect();
                match arguments {
                    Ok(arguments) => {
                        let mut inputs: Vec<_> = arguments
                            .into_iter()
                            .map(|(input, names)| {
                                named.extend(names);
                                input
                            })
                            .collect();
                        if form.is_some_and(|form| form.starts_with("WITHIN GROUP")) {
                            inputs.push(inputs[0]);
                        }
                        let resolution =
                            catalog.resolve_function(&catalog.search_path(), &name, &inputs);
                        (name, inputs, resolution)
                    }
                    Err(rejected) => (name, vec![], rejected),
                }
            };
            let shown = |chosen: &Chosen<'_>| format!("{name}({})", chosen.declared.join(","));
            // `regprocedure` text quotes some names `format_type` and the
            // probe leave bare.
            let bare = |text: &str| text.replace('"', "");
            let mut expected: Vec<_> = ["calls", "operators"]
                .iter()
                .filter_map(|key| probe[key].as_array())
                .flatten()
                .map(|value| bare(value.as_str().unwrap()))
                .collect();
            expected.sort();
            let compare = |produced: Vec<String>, differ: &mut Vec<String>| {
                let mut produced: Vec<_> = produced.iter().map(|name| bare(name)).collect();
                produced.sort();
                produced.dedup();
                if produced != expected {
                    differ.push(format!("{call}: reference {expected:?}, here {produced:?}"));
                }
            };
            match (sqlstate, &resolution) {
                (Some("42725"), Resolution::Ambiguous) | (Some("42883"), Resolution::Undefined) => {
                }
                (Some("42809"), Resolution::Unique(chosen))
                    if form.is_none()
                        && (matches!(
                            chosen.kind,
                            RoutineKind::Window | RoutineKind::OrderedSet { .. }
                        ) || chosen.kind == RoutineKind::Aggregate && inputs.is_empty()) => {}
                (Some("42809" | "0A000") | None, Resolution::Unique(_)) if form.is_some() => {}
                (Some("42883"), Resolution::Unique(chosen))
                    if form.is_some_and(|form| form.starts_with("WITHIN GROUP"))
                        && !chosen.kind.accepts_direct_arguments(inputs.len() - 1, 1) => {}
                (Some("42804" | "42846"), Resolution::Unique(_)) => {}
                (None, Resolution::Coercion) => compare(named.clone(), &mut differ),
                (None, Resolution::Unique(chosen)) => compare(
                    catalog
                        .implicit_cast_functions(&inputs, &chosen.params)
                        .into_iter()
                        .map(str::to_owned)
                        .chain([shown(chosen)])
                        .chain(named.iter().cloned())
                        .collect(),
                    &mut differ,
                ),
                (expected, resolved) => {
                    differ.push(format!("{call}: reference {expected:?}, here {resolved:?}"))
                }
            }
            compared += 1;
        }
        assert!(
            differ.is_empty(),
            "{} differ:\n{}",
            differ.len(),
            differ.join("\n")
        );
        assert!(compared > 0);
    }
}
