; Cartograph extraction queries -- Python
;
; Capture contract (shared by every language, see indexer/extract.py):
;   @def.<kind>        the *definition* node; its name comes from the `name`
;                      field, or from a language hook in extract.py
;   @ref.calls         the callee expression node of a call site
;   @ref.inherits      a supertype name node
;   @ref.instantiates  a constructor name node
;   @import            a whole import statement
;
; Enclosing scope is never encoded in the query: extract.py derives it from
; byte containment against the captured definitions, which keeps these files
; small and makes nesting (closures, methods, inner classes) work for free.

; --- definitions -----------------------------------------------------------

(function_definition) @def.function

(class_definition) @def.class

; Module-level SCREAMING_CASE assignments read as constants. extract.py filters
; on case so ordinary module-level locals don't pollute the graph.
(module (expression_statement (assignment left: (identifier)) @def.const))

; --- references ------------------------------------------------------------

(call function: [(identifier) (attribute)] @ref.calls)

(class_definition
  superclasses: (argument_list [(identifier) (attribute)] @ref.inherits))

; --- imports ---------------------------------------------------------------

(import_statement) @import
(import_from_statement) @import

; A class-like name can be a parameter or a variable instead. Keep these
; names out of the exception for common method names such as Store.open.
(parameters (identifier) @shadow)
(lambda_parameters (identifier) @shadow)
(list_splat_pattern (identifier) @shadow)
(dictionary_splat_pattern (identifier) @shadow)
(typed_parameter (identifier) @shadow)
(default_parameter name: (identifier) @shadow)
(typed_default_parameter name: (identifier) @shadow)
(assignment left: (_) @shadow)
(augmented_assignment left: (_) @shadow)
(named_expression name: (identifier) @shadow)
(for_statement left: (_) @shadow)
(for_in_clause left: (_) @shadow)
(case_clause (case_pattern) @shadow)
(as_pattern_target) @shadow
(wildcard_import) @shadow

; --- type bindings ---------------------------------------------------------
;
; These feed local type inference (see indexer/bindings.py). The pair of
; captures in each pattern is read together via QueryCursor.matches(), which is
; why bindings use `matches` while defs/refs use the flatter `captures`.
;
; Inference is intentionally shallow -- annotations and direct constructor
; calls only, no dataflow across functions. That covers the overwhelming
; majority of `receiver.method()` calls in annotated code while staying a
; single pass over the tree, and it never guesses: an unbound receiver stays
; unresolved rather than being matched on method name alone.

; def f(store: GraphStore)
(typed_parameter (identifier) @bind.target type: (type) @bind.type)

; store: GraphStore  /  self.conn: sqlite3.Connection  /  cur: Cursor = ...
(assignment left: [(identifier) (attribute)] @bind.target type: (type) @bind.type)

; store = GraphStore(...)  /  self.engine = Engine(...)
(assignment
  left: [(identifier) (attribute)] @bind.target
  right: (call function: [(identifier) (attribute)] @bind.ctor))

; self.store = store  -- an alias; resolved transitively against other bindings
(assignment
  left: (attribute) @bind.target
  right: (identifier) @bind.alias)
