; Cartograph extraction queries -- Go.
; See python.scm for the capture contract.

; --- definitions -----------------------------------------------------------

(function_declaration) @def.function
(method_declaration) @def.method

; Ordered most-specific-first; extract.py keeps the most specific kind when a
; node is captured by several patterns.
(type_spec type: (struct_type)) @def.struct
(type_spec type: (interface_type)) @def.interface
(type_spec) @def.type
(type_alias) @def.type

(const_spec) @def.const

; --- references ------------------------------------------------------------

(call_expression function: [(identifier) (selector_expression)] @ref.calls)

; Struct literals (`Foo{...}`) are Go's closest thing to instantiation.
(composite_literal type: [(type_identifier) (qualified_type)] @ref.instantiates)

; An embedded type in a struct/interface is Go's composition-as-inheritance.
(field_declaration type: (type_identifier) !name) @ref.inherits

; --- imports ---------------------------------------------------------------

(import_declaration) @import

; --- type bindings ---------------------------------------------------------
;
; Feeds local type inference (see indexer/bindings.py). Go is the language this
; pays off most in: almost every value is explicitly typed at its declaration,
; so inference here is closer to reading than to guessing.

; func (s *Store) Run(e Engine)  -- the receiver and the parameters alike
(parameter_declaration name: (identifier) @bind.target type: (_) @bind.type)

; var local Engine
(var_spec name: (identifier) @bind.target type: (_) @bind.type)

; The fields of a struct, scoped to the struct: this is what lets `s.conn.Exec()`
; resolve once `s` is known to be a *Store.
(field_declaration name: (field_identifier) @bind.target type: (_) @bind.type)

; other := Engine{}
(short_var_declaration
  left: (expression_list (identifier) @bind.target)
  right: (expression_list (composite_literal type: (_) @bind.ctor)))

; p := &Engine{}
(short_var_declaration
  left: (expression_list (identifier) @bind.target)
  right: (expression_list (unary_expression operand: (composite_literal type: (_) @bind.ctor))))
