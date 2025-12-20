import { useState } from "react";
import { api } from "../api/apiClient";
import ResultsList from "./ResultsList";

export default function SearchForm() {
	const [form, setForm] = useState({
		job_role: "",
		job_level: "",
		skills: "",
		assessment_type: "",
	});
	const [results, setResults] = useState([]);
	const [loading, setLoading] = useState(false);

	const handleSubmit = async () => {
		setLoading(true);
		const payload = {
			...form,
			skills: form.skills.split(",").map(s => s.trim()),
		};
		const res = await api.post("/recommend", payload);
		setResults(res.data.recommendations);
		setLoading(false);
	};

	return (
		<>
			<div className="bg-white p-6 rounded shadow">
				<input className="input" placeholder="Job Role"
					onChange={e => setForm({...form, job_role: e.target.value})} />
				<input className="input" placeholder="Job Level"
					onChange={e => setForm({...form, job_level: e.target.value})} />
				<input className="input" placeholder="Skills (comma separated)"
					onChange={e => setForm({...form, skills: e.target.value})} />
				<input className="input" placeholder="Assessment Type (optional)"
					onChange={e => setForm({...form, assessment_type: e.target.value})} />
				<button
					className="mt-4 bg-blue-600 text-white px-4 py-2 rounded"
					onClick={handleSubmit}>
					{loading ? "Loading..." : "Get Recommendations"}
				</button>
			</div>

			<ResultsList results={results} />
		</>
	);
}
