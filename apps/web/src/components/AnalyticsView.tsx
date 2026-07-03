type QuestionStat = { question_no: number; correct_rate: number; wrong_count: number; knowledge_point: string };

export function AnalyticsView({ stats }: { stats: QuestionStat[] }) {
  return (
    <table className="table">
      <thead><tr><th>Question</th><th>Knowledge point</th><th>Correct rate</th><th>Wrong count</th></tr></thead>
      <tbody>
        {stats.map((item) => (
          <tr key={item.question_no}>
            <td>Q{item.question_no}</td>
            <td>{item.knowledge_point}</td>
            <td>{Math.round(item.correct_rate * 100)}%</td>
            <td>{item.wrong_count}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
