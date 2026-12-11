import unittest

from src.agents import cute_symbols


class CuteSymbolTests(unittest.TestCase):
    def test_no_instance_of_gemm(self):
        report = cute_symbols.extract(
            'no instance of overloaded function "cute::gemm" matches '
            "the argument list"
        )
        self.assertEqual(report.symbols, ("gemm",))
        self.assertEqual(report.assertions, ())

    def test_undefined_identifier(self):
        report = cute_symbols.extract(
            'error: identifier "SM90_64x64x16_F16F16F16_SS" is undefined'
        )
        self.assertEqual(
            report.symbols, ("SM90_64x64x16_F16F16F16_SS",)
        )

    def test_missing_class_template(self):
        report = cute_symbols.extract(
            'class template "cute::SM90_64x64x16_F16F16F16_SS" is missing'
        )
        self.assertEqual(
            report.symbols, ("SM90_64x64x16_F16F16F16_SS",)
        )

    def test_missing_argument_list(self):
        report = cute_symbols.extract(
            'argument list for class template "cute::SM80_CP_ASYNC_'
            'CACHEALWAYS" is missing'
        )
        self.assertEqual(
            report.symbols, ("SM80_CP_ASYNC_CACHEALWAYS",)
        )

    def test_static_assertion_is_recorded_not_a_symbol(self):
        report = cute_symbols.extract(
            'static assertion failed with "No MMA matches SM120 '
            'for given data types."'
        )
        self.assertEqual(report.symbols, ())
        self.assertEqual(
            report.assertions,
            ("No MMA matches SM120 for given data types.",),
        )

    def test_order_is_textual_and_duplicates_are_removed(self):
        report = cute_symbols.extract(
            'identifier "first_symbol" is undefined\n'
            'no instance of overloaded function "cute::gemm"\n'
            'identifier "first_symbol" is undefined\n'
            'identifier "second_symbol" is undefined'
        )
        self.assertEqual(
            report.symbols, ("first_symbol", "gemm", "second_symbol")
        )

    def test_symbols_are_capped_at_six(self):
        report = cute_symbols.extract(
            "\n".join(
                f'identifier "symbol_{i}" is undefined'
                for i in range(10)
            )
        )
        self.assertEqual(len(report.symbols), 6)


if __name__ == "__main__":
    unittest.main()
