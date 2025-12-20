export default function ResultCard({ data }) {
	return (
		<div className="bg-white p-4 rounded shadow">
			<h3 className="font-bold text-lg">{data.assessment_name}</h3>
			<p className="text-sm text-gray-600">{data.description}</p>
			<p className="text-sm mt-2">Type: {data.assessment_type}</p>
			<p className="text-sm">Duration: {data.duration_minutes} min</p>
			<p className="text-sm">Score: {data.score.toFixed(2)}</p>
		</div>
	);
}
