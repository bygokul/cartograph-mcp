; Cartograph extraction queries -- TypeScript / TSX.
; Loaded *in addition to* javascript.scm (see indexer/languages.py), so this
; file only carries the type-level syntax that TS adds.

; --- definitions -----------------------------------------------------------

(interface_declaration) @def.interface
(type_alias_declaration) @def.type
(enum_declaration) @def.enum
(abstract_class_declaration) @def.class

; Ambient / overload declarations: no body, but they are the public contract
; an agent most often needs to read.
(function_signature) @def.function
(method_signature) @def.method

; --- references ------------------------------------------------------------

; `interface I extends J`
(extends_type_clause type: [(type_identifier) (generic_type) (nested_type_identifier)] @ref.inherits)

; `class K implements I`
(implements_clause [(type_identifier) (generic_type) (nested_type_identifier)] @ref.inherits)

; `class K extends Base` -- TS wraps the supertype in an extends_clause, unlike JS.
(extends_clause value: [(identifier) (member_expression)] @ref.inherits)

; --- type bindings ---------------------------------------------------------
;
; Feeds local type inference (see indexer/bindings.py). The `(type_annotation
; (_))` shape captures the type *inside* the annotation rather than the
; annotation node, so the captured text is `Conn` and not `: Conn`.

; run(e: Engine)
(required_parameter pattern: (identifier) @bind.target type: (type_annotation (_) @bind.type))
(optional_parameter pattern: (identifier) @bind.target type: (type_annotation (_) @bind.type))

; const local: Engine = make()
(variable_declarator
  name: (identifier) @bind.target
  type: (type_annotation (_) @bind.type))

; class field, declared or constructed -- scoped to the class, like Go's struct fields
(public_field_definition
  name: (property_identifier) @bind.target
  type: (type_annotation (_) @bind.type))

(public_field_definition
  name: (property_identifier) @bind.target
  value: (new_expression constructor: [(identifier) (member_expression)] @bind.ctor))
