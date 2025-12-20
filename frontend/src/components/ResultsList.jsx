import ResultCard from "./ResultCard";

export default function ResultsList({ results }) {
	if (!results.length) return null;
	return (
		<div className="mt-6 grid gap-4">
			{results.map((r, i) => (
				<ResultCard key={i} data={r} />
			))}
		</div>
	);
}
