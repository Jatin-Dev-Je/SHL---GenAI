import SearchForm from "./components/SearchForm";

export default function App() {
	return (
		<div className="min-h-screen bg-gray-100 p-6">
			<div className="max-w-5xl mx-auto">
				<h1 className="text-3xl font-bold mb-6 text-center">
					SHL Assessment Recommendation Engine
				</h1>
				<SearchForm />
			</div>
		</div>
	);
}
