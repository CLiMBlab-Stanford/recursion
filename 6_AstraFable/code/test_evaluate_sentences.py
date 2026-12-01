"""Offline checks: no API credentials, network requests, or charges."""
import csv
import json
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evaluate_sentences import parser, run
from model_clients import Evaluator


class EvaluationTests(unittest.TestCase):
    def test_checkpoint_and_resume_preserve_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, prompt, output = root / 'input.csv', root / 'prompt.txt', root / 'out.csv'
            source.write_text('id,sentence,result\n001,"A, B",\n002,C,\n003,,\n004,D,existing\n')
            original = source.read_bytes()
            prompt.write_text('Evaluate {sentence}')
            args = parser().parse_args([
                '--model', 'gpt-6-astra', '--file', str(source),
                '--prompt', str(prompt), '--sentence_column', 'sentence',
                '--result_column', 'result', '--output', str(output)])
            client = Mock()
            client.evaluate.side_effect = [('answer, with\nnewline', 123, 'first summary'), RuntimeError('temporary failure')]
            with self.assertRaisesRegex(RuntimeError, 'Data row 2'):
                run(args, lambda *a: client)
            self.assertEqual(source.read_bytes(), original)
            args.file = output
            client.evaluate.side_effect = None
            client.evaluate.return_value = ('second answer', 0, '')
            client.evaluate.reset_mock()
            run(args, lambda *a: client)
            client.evaluate.assert_called_once_with('Evaluate {sentence}', 'C', store_reasoning=True)
            with output.open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r['result'] for r in rows],
                             ['answer, with\nnewline', 'second answer', '', 'existing'])
            self.assertEqual(rows[0]['id'], '001')
            self.assertEqual([r['result_reasoning'] for r in rows], ['123', '0', '', ''])

    def test_openai_medium_and_truncation(self):
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.model, evaluator.max_tokens = 'gpt-6-astra', 16384
        evaluator.client = Mock()
        evaluator.client.responses.create.return_value = Mock(status='completed', output_text='yes',
            usage=Mock(output_tokens_details=Mock(reasoning_tokens=123)),
            output=[Mock(type='reasoning', summary=[Mock(type='summary_text', text='summary')])])
        self.assertEqual(evaluator.evaluate('{"label": 1} {sentence}', 'Test', True), ('yes', 123, 'summary'))
        payload = evaluator.client.responses.create.call_args.kwargs
        self.assertEqual(payload['reasoning'], {'effort': 'medium', 'summary': 'auto'})
        self.assertEqual(payload['instructions'], '{"label": 1} {sentence}')
        self.assertEqual(payload['input'], 'Test')
        evaluator.client.responses.create.return_value.status = 'incomplete'
        with self.assertRaises(RuntimeError):
            evaluator.evaluate('Judge', 'Test')

    @patch('model_clients.subprocess.run')
    def test_claude_medium_and_answer_only(self, execute):
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.model, evaluator.max_tokens = 'claude-fable-5-2', 16384
        evaluator.ant_path = '/opt/homebrew/bin/ant'
        response = {'stop_reason': 'end_turn',
                    'usage': {'output_tokens_details': {'thinking_tokens': 456}},
                    'content': [{'type': 'thinking', 'thinking': 'summary'}, {'type': 'text', 'text': 'yes'}]}
        execute.return_value = Mock(returncode=0, stdout=json.dumps(response))
        with patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'unused', 'ANTHROPIC_AUTH_TOKEN': 'unused'}):
            self.assertEqual(evaluator.evaluate('Judge', 'Test', True), ('yes', 456, 'summary'))
        payload = json.loads(execute.call_args.kwargs['input'])
        self.assertEqual(payload['output_config'], {'effort': 'medium'})
        self.assertEqual(payload['messages'][0]['content'], 'Test')
        self.assertEqual(payload['system'], 'Judge')
        self.assertEqual(payload['thinking'], {'type': 'adaptive', 'display': 'summarized'})
        self.assertNotIn('ANTHROPIC_API_KEY', execute.call_args.kwargs['env'])
        self.assertNotIn('ANTHROPIC_AUTH_TOKEN', execute.call_args.kwargs['env'])
        response['usage'] = None
        execute.return_value.stdout = json.dumps(response)
        with self.assertWarnsRegex(RuntimeWarning, 'blank count'):
            self.assertEqual(evaluator.evaluate('Judge', 'Test'), ('yes', None, ''))
        response['stop_reason'] = 'max_tokens'
        execute.return_value.stdout = json.dumps(response)
        with self.assertRaises(RuntimeError):
            evaluator.evaluate('Judge', 'Test')
        execute.return_value = Mock(returncode=1, stderr='login required')
        with self.assertRaisesRegex(RuntimeError, 'login required'):
            evaluator.evaluate('Judge', 'Test')
        execute.side_effect = subprocess.TimeoutExpired('ant', 600)
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
            evaluator.evaluate('Judge', 'Test')

    @patch('model_clients.shutil.which', return_value='/opt/homebrew/bin/ant')
    def test_claude_needs_no_api_key(self, which):
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(Evaluator('claude-fable-5-2').ant_path, which.return_value)


if __name__ == '__main__':
    unittest.main()
